"""The language table: everything the harness knows about each language.

A language can be a migration *source* as soon as it has file extensions: files
are split into units where that is safe, and otherwise migrated whole. To be a
*target* it also needs a `Toolchain`, because nothing is accepted unverified.

Languages missing here, or missing a toolchain, can be added in config.yaml
under `languages:` (see `register_custom`).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

DEBIAN = "debian:trixie-slim"


@dataclass(frozen=True)
class Toolchain:
    """How to check code in a container. `check` and `test` are sh scripts run
    in the target directory; `check` gets the changed files as arguments.

    By convention a test is a file matching `test_files`; for languages without
    a standard test runner it is a program that exits non-zero on failure."""
    check: str = ""
    test: str = ""
    test_files: tuple[str, ...] = ()
    base: str = DEBIAN
    apt: tuple[str, ...] = ()
    setup: str = ""   # extra Dockerfile lines
    image: str = ""   # use this existing image instead of building one

    def dockerfile(self) -> str:
        lines = [f"FROM {self.base}"]
        if self.apt:
            lines.append(
                "RUN apt-get update && apt-get install -y --no-install-recommends "
                + " ".join(self.apt) + " && rm -rf /var/lib/apt/lists/*"
            )
        if self.setup:
            lines.append(self.setup.strip())
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class Language:
    name: str
    title: str
    extensions: tuple[str, ...]          # the first is used for new files
    aliases: tuple[str, ...] = ()
    grammar: str = ""                    # tree-sitter grammar used to split files
    case_insensitive: bool = False
    source_notes: str = ""               # what translations from it get wrong
    target_notes: str = ""               # what code written in it must respect
    toolchain: Toolchain | None = field(default=None, repr=False)


# ── Script building blocks ──────────────────────────────────────────────

def _each(command: str) -> str:
    """Run a command on every changed file; fail if any fails."""
    return f'rc=0; for f in "$@"; do {command} || rc=1; done; exit $rc'


def _run_tests(ext: str, command: str) -> str:
    """Run every test program; fail if any fails."""
    return (
        f"rc=0; for f in $(find . -name 'test_*.{ext}' -o -name '*_test.{ext}' | sort); do "
        f'{command} || {{ echo "FAILED: $f"; rc=1; }}; done; exit $rc'
    )


def _test_globs(ext: str) -> tuple[str, ...]:
    return (f"test_*.{ext}", f"*_test.{ext}")


# C and C++: link each test program with every source that has no main()
def _c_tests(compiler: str, ext: str) -> str:
    return (
        f"libs=$(find . -name '*.{ext}' ! -name 'test_*' ! -name '*_test.*' "
        r"-exec grep -LE '\bmain[[:space:]]*\(' {} +); "
        + _run_tests(ext, f'{compiler} -I. -Iinclude -o /tmp/t "$f" $libs -lm && /tmp/t')
    )


# Fortran modules must be compiled before their users; retry until nothing moves
_FORTRAN_OBJECTS = r"""
mkdir -p /tmp/o; todo=$(find . \( -iname '*.f90' -o -iname '*.f95' -o -iname '*.f03' -o -iname '*.f' -o -iname '*.for' \) ! -name 'test_*' ! -name '*_test.*' | sort)
while [ -n "$todo" ]; do next=""; : > /tmp/errors
  for f in $todo; do gfortran -c -J/tmp/o -o "/tmp/o/$(echo "$f" | tr / _).o" "$f" 2>>/tmp/errors || next="$next $f"; done
  [ "$next" = "$todo" ] && { cat /tmp/errors >&2; exit 1; }; todo="$next"; [ -z "$(echo $next)" ] && break
done
"""

_JUNIT = (
    "ADD https://repo1.maven.org/maven2/org/junit/platform/junit-platform-console-standalone/"
    "1.11.4/junit-platform-console-standalone-1.11.4.jar /opt/junit.jar\nRUN chmod 644 /opt/junit.jar"
)
_JVM_TESTS = ("*Test.{ext}", "*Tests.{ext}", "Test*.{ext}")
_RUN_JUNIT = "java -jar /opt/junit.jar execute --class-path /tmp/c --scan-class-path /tmp/c --disable-banner --details=tree"


def _dotnet(ext: str) -> Toolchain:
    # Tests are a console project named *Test(s): exit code 0 means success
    return Toolchain(
        base="mcr.microsoft.com/dotnet/sdk:9.0",
        setup="ENV DOTNET_CLI_HOME=/tmp DOTNET_NOLOGO=1 DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_GENERATE_ASPNET_CERTIFICATE=false",
        check=f"rc=0; for p in $(find . -name '*.{ext}proj'); do dotnet build \"$p\" -v q --nologo || rc=1; done; exit $rc",
        test=(
            f"rc=0; for p in $(find . -name '*Test.{ext}proj' -o -name '*Tests.{ext}proj'); do "
            "if grep -q 'Microsoft.NET.Test.Sdk' \"$p\"; then dotnet test \"$p\" --nologo -v q; "
            "else dotnet run --project \"$p\"; fi || rc=1; done; exit $rc"
        ),
        test_files=(f"*Test.{ext}proj", f"*Tests.{ext}proj"),
    )


_NODE_PATH = 'PATH="$PWD/node_modules/.bin:$PATH"; '
_NODE_TESTS = (
    _NODE_PATH + "if [ -x node_modules/.bin/jest ]; then jest --cacheDirectory=/tmp/jest; "
    "elif [ -x node_modules/.bin/vitest ]; then vitest run; else node --test; fi"
)
_JS_TEST_FILES = ("*.test.*", "*.spec.*", "test_*.*js", "test_*.ts", "*_test.*js", "*_test.ts")

_TOOLCHAINS: dict[str, Toolchain] = {
    # ── Mainstream ──
    "python": Toolchain(
        apt=("python3", "python3-pytest"),
        check='python3 -m py_compile "$@"',
        test="python3 -m pytest -x --tb=short -p no:cacheprovider",
        test_files=_test_globs("py"),
    ),
    "javascript": Toolchain(
        base="node:24-slim", check=_each('node --check "$f"'), test=_NODE_TESTS, test_files=_JS_TEST_FILES,
    ),
    "typescript": Toolchain(
        base="node:24-slim", setup="RUN npm install -g typescript@5",
        check=_NODE_PATH + 'if [ -f tsconfig.json ]; then tsc --noEmit; else tsc --noEmit --strict --target es2022 --module nodenext --allowImportingTsExtensions --skipLibCheck "$@"; fi',
        test=_NODE_TESTS, test_files=_JS_TEST_FILES,
    ),
    "java": Toolchain(
        apt=("default-jdk-headless",), setup=_JUNIT,
        check="javac -d /tmp/c -cp '/opt/junit.jar:lib/*' -sourcepath .:src/main/java:src/test/java \"$@\"",
        test="javac -d /tmp/c -cp '/opt/junit.jar:lib/*' $(find . -name '*.java') && " + _RUN_JUNIT,
        test_files=tuple(g.format(ext="java") for g in _JVM_TESTS),
    ),
    "kotlin": Toolchain(
        apt=("default-jdk-headless", "curl", "ca-certificates", "unzip"),
        setup=_JUNIT + "\nRUN curl -fsSL https://github.com/JetBrains/kotlin/releases/download/v2.1.0/kotlin-compiler-2.1.0.zip"
              " -o /tmp/k.zip && unzip -q /tmp/k.zip -d /opt && rm /tmp/k.zip\nENV PATH=/opt/kotlinc/bin:$PATH",
        check="kotlinc -nowarn -cp /opt/junit.jar -d /tmp/c $(find . -name '*.kt')",
        test="kotlinc -nowarn -cp /opt/junit.jar -d /tmp/c $(find . -name '*.kt') && "
             + _RUN_JUNIT.replace("--class-path /tmp/c", "--class-path /tmp/c:/opt/kotlinc/lib/kotlin-stdlib.jar"),
        test_files=tuple(g.format(ext="kt") for g in _JVM_TESTS),
    ),
    "csharp": _dotnet("cs"),
    "vbnet": _dotnet("vb"),
    "fsharp": _dotnet("fs"),
    "c": Toolchain(
        apt=("gcc", "libc6-dev", "make"),
        check=_each('gcc -fsyntax-only -Wall -Werror=implicit-function-declaration -I. -Iinclude "$f"'),
        test=_c_tests("gcc", "c"), test_files=_test_globs("c"),
    ),
    "cpp": Toolchain(
        apt=("g++", "make"),
        check=_each('g++ -std=c++20 -fsyntax-only -Wall -I. -Iinclude "$f"'),
        test=_c_tests("g++ -std=c++20", "cpp"), test_files=_test_globs("cpp"),
    ),
    "go": Toolchain(
        base="golang:1.25", setup="ENV GOFLAGS=-mod=mod GOCACHE=/tmp/go GOTOOLCHAIN=local",
        check="go build ./... && go vet ./...", test="go test ./...", test_files=("*_test.go",),
    ),
    "rust": Toolchain(
        base="rust:1-slim", setup="ENV CARGO_TARGET_DIR=/tmp/target",
        check='if [ -f Cargo.toml ]; then cargo check --offline -q; else '
              + _each('rustc --edition 2021 --crate-type lib --emit=metadata -o /tmp/x "$f"') + "; fi",
        test="cargo test --offline -q", test_files=("tests/*.rs", "test_*.rs", "*_test.rs", "tests.rs"),
    ),
    "ruby": Toolchain(
        apt=("ruby", "ruby-minitest"), check=_each('ruby -c "$f"'),
        test=_run_tests("rb", 'ruby -I. -Ilib "$f"'), test_files=_test_globs("rb"),
    ),
    "php": Toolchain(
        apt=("php-cli", "phpunit"), check=_each('php -l "$f"'),
        test='PATH="$PWD/vendor/bin:$PATH"; if [ -f phpunit.xml ] || [ -f phpunit.xml.dist ]; then phpunit --do-not-cache-result; else '
             'rc=0; for f in $(find . -name "*Test.php" ! -path "./vendor/*"); do phpunit --do-not-cache-result "$f" || rc=1; done; exit $rc; fi',
        test_files=("*Test.php",),
    ),
    "perl": Toolchain(
        apt=("perl",), check=_each('perl -I. -Ilib -c "$f"'), test="prove -I. -Ilib -r .", test_files=("*.t",),
    ),
    "lua": Toolchain(
        apt=("lua5.4",), check=_each('luac5.4 -p "$f"'),
        test=_run_tests("lua", 'lua5.4 "$f"'), test_files=_test_globs("lua"),
    ),
    "bash": Toolchain(
        apt=("bash",), check=_each('bash -n "$f"'),
        test=_run_tests("sh", 'bash "$f"'), test_files=_test_globs("sh"),
    ),
    "swift": Toolchain(
        base="swift:6.0", check="if [ -f Package.swift ]; then swift build --scratch-path /tmp/b; else "
                                "swiftc -typecheck $(find . -name '*.swift' ! -name 'test_*'); fi",
        test="if [ -f Package.swift ]; then swift test --scratch-path /tmp/b; else rc=0; for f in $(find . -name 'test_*.swift'); do "
             "mkdir -p /tmp/s && cp \"$f\" /tmp/s/main.swift && swiftc -o /tmp/t /tmp/s/main.swift "
             "$(find . -name '*.swift' ! -name 'test_*') && /tmp/t || rc=1; done; exit $rc; fi",
        test_files=("test_*.swift", "*Tests.swift"),
    ),
    "dart": Toolchain(
        base="dart:stable", check='dart analyze --no-fatal-warnings "$@"',
        test=_run_tests("dart", 'dart run "$f"'), test_files=_test_globs("dart"),
    ),
    "scala": Toolchain(
        apt=("default-jdk-headless", "curl", "ca-certificates"),
        setup="RUN mkdir /opt/scala && curl -fsSL https://github.com/scala/scala3/releases/download/3.3.4/scala3-3.3.4.tar.gz"
              " | tar xz -C /opt/scala --strip-components=1\nENV PATH=/opt/scala/bin:$PATH",
        check="mkdir -p /tmp/c && scalac -d /tmp/c $(find . -name '*.scala')",
        # A test is an object with a main method, named like its file
        test="mkdir -p /tmp/c && scalac -d /tmp/c $(find . -name '*.scala') && rc=0; [ $? = 0 ] || exit 1; "
             "for f in $(find . -name '*Test.scala'); do scala -cp /tmp/c \"$(basename \"$f\" .scala)\" || rc=1; done; exit $rc",
        test_files=("*Test.scala",),
    ),
    # ── Scientific and functional ──
    "r": Toolchain(
        apt=("r-base-core",), check=_each('Rscript -e \'invisible(parse(commandArgs(TRUE)[1]))\' "$f"'),
        test=_run_tests("R", 'Rscript "$f"'), test_files=_test_globs("R"),
    ),
    "julia": Toolchain(
        base="julia:1", setup="ENV JULIA_DEPOT_PATH=/tmp/julia",
        check=_each('julia --startup-file=no -e \'ex = Meta.parseall(read(ARGS[1], String)); '
                    'for a in ex.args; a isa Expr && a.head in (:error, :incomplete) && (println(stderr, ARGS[1], ": ", a); exit(1)); end\' "$f"'),
        test=_run_tests("jl", 'julia --startup-file=no "$f"'), test_files=_test_globs("jl"),
    ),
    "haskell": Toolchain(
        apt=("ghc",), check='ghc -fno-code -i. "$@"',
        test="rc=0; for f in $(find . -name 'Test*.hs' -o -name '*Test.hs'); do runghc -i. \"$f\" || rc=1; done; exit $rc",
        test_files=("Test*.hs", "*Test.hs"),
    ),
    "ocaml": Toolchain(
        apt=("ocaml-nox",),
        check="mkdir -p /tmp/o && cp -r . /tmp/o && cd /tmp/o && ocamlc -c $(ocamldep -sort $(find . -name '*.ml' -o -name '*.mli'))",
        test="mkdir -p /tmp/o && cp -r . /tmp/o && cd /tmp/o && rc=0; libs=$(ocamldep -sort $(find . -name '*.ml' ! -name 'test_*')); "
             "for f in $(find . -name 'test_*.ml'); do ocamlc -I . -o /tmp/t $libs \"$f\" && /tmp/t || rc=1; done; exit $rc",
        test_files=("test_*.ml",),
    ),
    "erlang": Toolchain(
        apt=("erlang-base", "erlang-eunit", "erlang-dev"), check='erlc -o /tmp "$@"',
        test="erlc -o /tmp $(find . -name '*.erl') && rc=0; [ $? = 0 ] || exit 1; for f in $(find . -name '*_tests.erl'); do "
             "m=$(basename \"$f\" .erl); erl -noshell -pa /tmp -eval \"case eunit:test($m) of ok -> halt(0); _ -> halt(1) end.\" || rc=1; done; exit $rc",
        test_files=("*_tests.erl",),
    ),
    "elixir": Toolchain(
        apt=("elixir", "erlang-eunit", "erlang-dev"), setup="ENV LC_ALL=C.UTF-8 ERL_FLAGS=+fnu",
        check="mkdir -p /tmp/e && elixirc -o /tmp/e $(find . -name '*.ex')",
        test="mkdir -p /tmp/e && elixirc -o /tmp/e $(find . -name '*.ex') && rc=0; [ $? = 0 ] || exit 1; "
             "for f in $(find . -name '*_test.exs'); do elixir -pa /tmp/e \"$f\" || rc=1; done; exit $rc",
        test_files=("*_test.exs",),
    ),
    "commonlisp": Toolchain(
        apt=("sbcl",),
        check=_each('sbcl --noinform --non-interactive --eval \'(multiple-value-bind (out warn fail) '
                    '(compile-file (second sb-ext:*posix-argv*) :output-file "/tmp/x.fasl") (declare (ignore warn)) '
                    "(sb-ext:exit :code (if (or fail (null out)) 1 0)))' --end-toplevel-options \"$f\"")
        .replace("(second sb-ext:*posix-argv*)", "(car (last sb-ext:*posix-argv*))"),
        test=_run_tests("lisp", 'sbcl --script "$f"'), test_files=_test_globs("lisp"),
    ),
    "tcl": Toolchain(
        apt=("tcl",), check=_each('echo \'set f [open [lindex $argv 0]]; if {![info complete [read $f]]} {puts stderr "$argv: unbalanced braces or quotes"; exit 1}\' > /tmp/c.tcl; tclsh /tmp/c.tcl "$f"'),
        test=_run_tests("tcl", 'tclsh "$f"'), test_files=_test_globs("tcl"),
    ),
    # ── Older languages ──
    "cobol": Toolchain(
        apt=("gnucobol4", "make"),
        check=_each('cobc -fsyntax-only -I. -Icopybooks $(case "$f" in *.cob|*.cobf) echo -free;; esac) "$f"'),
        test="libs=$(find . \\( -iname '*.cbl' -o -iname '*.cob' \\) ! -iname 'test_*' ! -iname '*_test.*'); "
             + _run_tests("cbl", 'cobc -x -I. -Icopybooks -o /tmp/t "$f" $libs && /tmp/t'),
        test_files=_test_globs("cbl"),
    ),
    "fortran": Toolchain(
        apt=("gfortran", "make"), check=_FORTRAN_OBJECTS,
        test="(" + _FORTRAN_OBJECTS + ") || exit 1; "
             + _run_tests("f90", 'gfortran -I/tmp/o -J/tmp/o -o /tmp/t "$f" $(find /tmp/o -name "*.o") && /tmp/t'),
        test_files=_test_globs("f90"),
    ),
    "pascal": Toolchain(
        apt=("fp-compiler", "fp-units-rtl", "make"),
        check=_each('fpc -v0ew -Cn -Fu. -FE/tmp "$f"'),
        test=_run_tests("pas", 'fpc -v0ew -Fu. -FE/tmp -o/tmp/t "$f" && /tmp/t'), test_files=_test_globs("pas"),
    ),
    "ada": Toolchain(
        apt=("gnat", "make"), check=_each('gnatmake -q -c -gnatc -D /tmp -I. "$f"'),
        test=_run_tests("adb", 'gnatmake -q -D /tmp -I. -o /tmp/t "$f" && /tmp/t'), test_files=_test_globs("adb"),
    ),
}

# ── Notes added to the prompts ──────────────────────────────────────────

_SOURCE_NOTES = {
    "cobol": "PIC clauses fix the size, scale and sign of numbers: arithmetic is decimal and truncates to the "
             "receiving field unless ROUNDED, and overflow drops high digits unless ON SIZE ERROR. Use exact decimals, "
             "never floats. Fields are space- or zero-padded; REDEFINES overlays memory; PERFORM THRU and fall-through "
             "between paragraphs matter; tables are 1-based; WORKING-STORAGE keeps its values between calls.",
    "fortran": "Arrays are 1-based and column-major. Without IMPLICIT NONE, names starting with I-N are integers. "
               "Integer division truncates. Arguments are passed by reference; COMMON and EQUIVALENCE share memory; "
               "initialized locals are SAVEd; DO trip counts are fixed on entry; fixed-form uses columns 1-72.",
    "pascal": "Arrays use declared bounds, sets and subranges are checked, strings are 1-based, var parameters are "
              "by reference, and AND/OR may not short-circuit.",
    "ada": "Ranges and constraints raise Constraint_Error; keep those checks. Tasks and protected objects are concurrent.",
    "vb6": "Integer is 16-bit and Long 32-bit, both raising on overflow; arguments are ByRef by default; CInt and Round "
           "use banker's rounding; And/Or do not short-circuit; On Error Resume Next hides errors; Variants convert "
           "implicitly; array bounds follow Option Base.",
    "basic": "Undeclared variables are 0 or empty strings, all variables may be global, and GOTO/GOSUB and line "
             "numbers define control flow. Type suffixes ($ % & ! #) set types.",
    "rpg": "Fixed-format columns, indicators, the implicit program cycle and packed decimals carry meaning; keep decimal precision.",
    "pli": "FIXED DECIMAL precision and scale rules, ON-conditions, BASED storage and no reserved words.",
    "jcl": "Step order, COND/IF return-code logic and dataset dispositions are the behaviour.",
    "mumps": "Evaluation is strictly left to right without operator precedence; globals (^) are persistent; "
             "strings coerce to numbers by leading digits.",
    "assembly": "Registers, flags, overflow width, memory layout and calling conventions carry the behaviour.",
    "perl": "Context (list or scalar) changes results; watch autovivification, $_ and regex captures.",
    "c": "Watch integer promotion and overflow, pointer aliasing, manual memory ownership, macros and undefined behaviour.",
    "foxpro": "Commands act on the current work area, record pointer and SET options; string = compares by prefix unless SET EXACT ON.",
    "abap": "Internal tables, header lines, sy-subrc checks and packed decimals; keep SELECT and authority-check semantics.",
    "rexx": "All values are strings with arbitrary-precision decimal arithmetic; uninitialized variables equal their own name.",
    "apl": "Evaluation is right to left without precedence; index origin (⎕IO) may be 0 or 1.",
}
_TARGET_NOTES = {
    "java": "A public class must be in a file of the same name; choose the file name accordingly.",
    "kotlin": "All .kt files are compiled together, so avoid duplicate top-level names.",
    "csharp": "Files belong to the target's existing .csproj project.",
    "vbnet": "Files belong to the target's existing .vbproj project.",
    "fsharp": "New files must be listed in the target's .fsproj in dependency order.",
    "haskell": "The file name must match the module name.",
    "erlang": "The file name must match the module name.",
    "ada": "File names are the lower-case unit name; specifications go in .ads and bodies in .adb.",
    "cobol": "Use fixed format (code in columns 8-72) in .cbl files.",
    "go": "All files in a directory share one package.",
}

# name, title, extensions, aliases, grammar for splitting, case-insensitive
_TABLE: list[tuple[str, str, str, str, str, bool]] = [
    ("python", "Python", ".py", "py python2 python3", "", False),
    ("typescript", "TypeScript", ".ts .tsx .mts .cts", "ts", "", False),
    ("javascript", "JavaScript", ".js .jsx .mjs .cjs", "js node", "", False),
    ("java", "Java", ".java", "", "java", False),
    ("kotlin", "Kotlin", ".kt .kts", "kt", "kotlin", False),
    ("scala", "Scala", ".scala .sc", "", "scala", False),
    ("groovy", "Groovy", ".groovy .gvy", "", "", False),
    ("clojure", "Clojure", ".clj .cljs .cljc", "", "", False),
    ("csharp", "C#", ".cs", "c# cs", "csharp", False),
    ("vbnet", "Visual Basic .NET", ".vb", "vb.net", "", True),
    ("fsharp", "F#", ".fs .fsi .fsx", "f# fs", "", False),
    ("c", "C", ".c .h", "ansi-c", "c", False),
    ("cpp", "C++", ".cpp .cc .cxx .hpp .hh .hxx .h", "c++ cxx", "cpp", False),
    ("objectivec", "Objective-C", ".m .mm .h", "objective-c objc", "objc", False),
    ("swift", "Swift", ".swift", "", "swift", False),
    ("go", "Go", ".go", "golang", "go", False),
    ("rust", "Rust", ".rs", "rs", "rust", False),
    ("zig", "Zig", ".zig", "", "", False),
    ("d", "D", ".d", "dlang", "", False),
    ("nim", "Nim", ".nim", "", "", False),
    ("ruby", "Ruby", ".rb", "rb", "ruby", False),
    ("php", "PHP", ".php .inc .php5", "", "php", False),
    ("perl", "Perl", ".pl .pm .t .cgi", "", "", False),
    ("raku", "Raku", ".raku .rakumod .p6", "perl6", "", False),
    ("lua", "Lua", ".lua", "", "lua", False),
    ("dart", "Dart", ".dart", "", "", False),
    ("bash", "Shell script", ".sh .bash .ksh .zsh", "shell sh ksh", "", False),
    ("powershell", "PowerShell", ".ps1 .psm1", "pwsh", "", True),
    ("batch", "Windows batch", ".bat .cmd", "bat", "", True),
    ("awk", "AWK", ".awk", "", "", False),
    ("r", "R", ".R .r", "", "", False),
    ("julia", "Julia", ".jl", "", "", False),
    ("matlab", "MATLAB", ".m", "octave", "", False),
    ("sas", "SAS", ".sas", "", "", True),
    ("haskell", "Haskell", ".hs", "", "", False),
    ("ocaml", "OCaml", ".ml .mli", "", "", False),
    ("sml", "Standard ML", ".sml", "", "", False),
    ("erlang", "Erlang", ".erl .hrl", "", "", False),
    ("elixir", "Elixir", ".ex .exs", "", "", False),
    ("commonlisp", "Common Lisp", ".lisp .lsp .cl", "lisp common-lisp", "", True),
    ("scheme", "Scheme", ".scm .ss .rkt", "racket", "", False),
    ("elisp", "Emacs Lisp", ".el", "", "", False),
    ("prolog", "Prolog", ".pro .pl", "", "", False),
    ("tcl", "Tcl", ".tcl", "", "", False),
    ("solidity", "Solidity", ".sol", "", "", False),
    ("sql", "SQL", ".sql", "", "", True),
    ("plsql", "Oracle PL/SQL", ".pks .pkb .pls .plsql .sql", "pl/sql", "", True),
    ("tsql", "Transact-SQL", ".sql .tsql", "t-sql sybase", "", True),
    ("vhdl", "VHDL", ".vhd .vhdl", "", "", True),
    ("verilog", "Verilog", ".v .sv", "systemverilog", "", False),
    # Older languages
    ("cobol", "COBOL", ".cbl .cob .cpy .cobol", "", "", True),
    ("fortran", "Fortran", ".f90 .f95 .f03 .f08 .f .for .f77 .ftn", "fortran77 f77 f90", "fortran", True),
    ("pascal", "Pascal", ".pas .pp .p", "turbo-pascal freepascal", "", True),
    ("delphi", "Delphi", ".pas .dpr .dpk", "object-pascal", "", True),
    ("modula2", "Modula-2", ".mod .def", "modula-2", "", False),
    ("oberon", "Oberon", ".ob .ob2 .mod", "", "", False),
    ("ada", "Ada", ".adb .ads .ada", "", "", True),
    ("basic", "BASIC", ".bas .bi", "qbasic quickbasic gwbasic freebasic", "", True),
    ("vb6", "Visual Basic 6", ".bas .cls .frm .ctl", "vb visualbasic visual-basic", "", True),
    ("vba", "VBA", ".bas .cls .frm .vba", "", "", True),
    ("vbscript", "VBScript", ".vbs .asp", "asp classic-asp", "", True),
    ("pli", "PL/I", ".pli .pl1", "pl/i pl1", "", True),
    ("rpg", "RPG", ".rpg .rpgle .sqlrpgle .rpg36", "rpgle rpg4", "", True),
    ("cl400", "IBM i CL", ".clp .clle", "clp", "", True),
    ("jcl", "JCL", ".jcl .prc", "", "", True),
    ("rexx", "REXX", ".rexx .rex .rx", "", "", True),
    ("easytrieve", "Easytrieve", ".ezt .ezy", "", "", True),
    ("natural", "Natural", ".nsp .nsn .nsa .nsl .nss", "", "", True),
    ("abap", "ABAP", ".abap", "", "", True),
    ("mumps", "MUMPS", ".m .mps .int .mac", "m-lang cache-objectscript", "", False),
    ("foxpro", "Visual FoxPro", ".prg .vcx .scx", "vfp", "", True),
    ("clipper", "Clipper / dBASE", ".prg", "dbase xbase harbour", "", True),
    ("powerbuilder", "PowerBuilder", ".sru .srw .srf .srd .srm", "powerscript", "", True),
    ("progress", "Progress 4GL", ".p .w .i .cls", "openedge abl", "", True),
    ("informix4gl", "Informix 4GL", ".4gl", "4gl", "", True),
    ("smalltalk", "Smalltalk", ".st", "", "", False),
    ("forth", "Forth", ".fs .fth .4th .forth", "", "", True),
    ("apl", "APL", ".apl .dyalog", "", "", False),
    ("j", "J", ".ijs", "", "", False),
    ("algol", "ALGOL", ".alg .a68 .algol", "algol60 algol68", "", True),
    ("simula", "Simula", ".sim", "", "", True),
    ("snobol", "SNOBOL4", ".sno .spt", "snobol4", "", False),
    ("icon", "Icon", ".icn", "", "", False),
    ("eiffel", "Eiffel", ".e", "", "", True),
    ("logo", "Logo", ".lgo .logo", "", "", True),
    ("bcpl", "BCPL", ".b .bcpl", "", "", False),
    ("assembly", "Assembly", ".asm .s .S .mlc .a51", "asm hlasm", "", True),
    ("actionscript", "ActionScript", ".as", "", "", False),
    ("coldfusion", "ColdFusion", ".cfm .cfc", "cfml", "", True),
]


class LanguageError(ValueError):
    """An unknown language, or one that cannot be used this way."""


_languages: dict[str, Language] = {}
_by_alias: dict[str, str] = {}


def _register(language: Language) -> None:
    _languages[language.name] = language
    for alias in (language.name, *language.aliases):
        _by_alias[alias.lower()] = language.name


def reset() -> None:
    """Restore the built-in table (drops languages added from config)."""
    _languages.clear()
    _by_alias.clear()
    for name, title, extensions, aliases, grammar, insensitive in _TABLE:
        _register(Language(
            name=name, title=title, extensions=tuple(extensions.split()),
            aliases=tuple(aliases.split()), grammar=grammar, case_insensitive=insensitive,
            source_notes=_SOURCE_NOTES.get(name, ""), target_notes=_TARGET_NOTES.get(name, ""),
            toolchain=_TOOLCHAINS.get(name),
        ))


reset()


def all_languages() -> list[Language]:
    return list(_languages.values())


def find_language(name: str) -> Language | None:
    return _languages.get(_by_alias.get(name.strip().lower(), ""))


def get_language(name: str) -> Language:
    language = find_language(name)
    if language is None:
        raise LanguageError(
            f"Unknown language {name!r}. Run `mig languages` for the list, or add it "
            "under `languages:` in config.yaml."
        )
    return language


def title_of(name: str) -> str:
    language = find_language(name)
    return language.title if language else name


def register_custom(entries: dict[str, dict[str, Any]]) -> None:
    """Add or change languages from config.yaml:

        languages:
          natural:
            extensions: [".nsp"]
            image: my-registry/natural:1     # or base / apt / setup to build one
            check: 'natcheck "$@"'
            test: ./run_tests.sh
            test_files: ["test_*.nsp"]
    """
    tool_keys = {"image", "base", "apt", "setup", "check", "test", "test_files"}
    lang_keys = {"title", "extensions", "aliases", "source_notes", "target_notes", "case_insensitive"}
    for name, raw in (entries or {}).items():
        raw = dict(raw or {})
        if unknown := set(raw) - tool_keys - lang_keys:
            raise LanguageError(f"languages.{name}: unknown setting(s) {', '.join(sorted(unknown))}")
        for key in ("extensions", "aliases", "apt", "test_files"):
            if key in raw:
                if not isinstance(raw[key], list):
                    raise LanguageError(f"languages.{name}.{key} must be a list")
                raw[key] = tuple(str(v) for v in raw[key])
        current = find_language(name)
        if current is None:
            if not raw.get("extensions"):
                raise LanguageError(f"languages.{name}: a new language needs `extensions`")
            current = Language(name=name.lower(), title=name, extensions=raw["extensions"])
        toolchain = current.toolchain
        tools = {k: v for k, v in raw.items() if k in tool_keys}
        if tools:
            toolchain = replace(toolchain or Toolchain(), **tools)
        _register(replace(current, toolchain=toolchain, **{k: v for k, v in raw.items() if k in lang_keys}))
