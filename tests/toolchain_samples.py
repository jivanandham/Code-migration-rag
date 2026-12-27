"""One tiny project per target language: `inc` adds 1, and a test checks it.

Each entry is (file to migrate, its code, other files). The code contains
"+ 1" exactly once, so a wrong-value variant can be derived from it."""

_CS = '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net9.0</TargetFramework>{}</PropertyGroup>{}</Project>'

SAMPLES: dict[str, tuple[str, str, dict[str, str]]] = {
    "python": ("inc.py", "def inc(x):\n    return x + 1\n",
               {"test_inc.py": "from inc import inc\ndef test_inc(): assert inc(1) == 2\n"}),
    "javascript": ("inc.js", "function inc(x) { return x + 1; }\nmodule.exports = { inc };\n",
                   {"inc.test.js": "const t = require('node:test'), a = require('node:assert');\nt('inc', () => a.equal(require('./inc.js').inc(1), 2));\n"}),
    "typescript": ("inc.ts", "export function inc(x: number): number { return x + 1; }\n",
                   {"package.json": '{"type": "module"}',
                    "inc.test.ts": "import test from 'node:test'; import assert from 'node:assert'; import { inc } from './inc.ts';\ntest('inc', () => assert.equal(inc(1), 2));\n"}),
    "java": ("Inc.java", "public class Inc { public static int inc(int x) { return x + 1; } }\n",
             {"IncTest.java": "import org.junit.jupiter.api.*;\nclass IncTest { @Test void t() { Assertions.assertEquals(2, Inc.inc(1)); } }\n"}),
    "kotlin": ("Inc.kt", "fun inc(x: Int): Int = x + 1\n",
               {"IncTest.kt": "import org.junit.jupiter.api.*\nclass IncTest { @Test fun t() { Assertions.assertEquals(2, inc(1)) } }\n"}),
    "scala": ("Inc.scala", "object Inc { def inc(x: Int): Int = x + 1 }\n",
              {"IncTest.scala": "object IncTest { def main(a: Array[String]): Unit = if (Inc.inc(1) != 2) sys.exit(1) }\n"}),
    "csharp": ("Inc.cs", "public static class Inc { public static int Do(int x) { return x + 1; } }\n",
               {"IncTest.csproj": _CS.format("", ""), "Program.cs": "return Inc.Do(1) == 2 ? 0 : 1;\n"}),
    "vbnet": ("Inc.vb", "Public Module Inc\n  Public Function Add(x As Integer) As Integer\n    Return x + 1\n  End Function\nEnd Module\n",
              {"IncTest.vbproj": _CS.format("<StartupObject>Program</StartupObject><RootNamespace></RootNamespace>", ""),
               "Program.vb": "Module Program\n  Function Main() As Integer\n    Return If(Inc.Add(1) = 2, 0, 1)\n  End Function\nEnd Module\n"}),
    "fsharp": ("Inc.fs", "module Inc\nlet inc (x: int) : int = x + 1\n",
               {"IncTest.fsproj": _CS.format("", '<ItemGroup><Compile Include="Inc.fs" /><Compile Include="Program.fs" /></ItemGroup>'),
                "Program.fs": "module Program\n[<EntryPoint>]\nlet main _ = if Inc.inc 1 = 2 then 0 else 1\n"}),
    "c": ("inc.c", "int inc(int x) { return x + 1; }\n",
          {"test_inc.c": "int inc(int);\nint main(void) { return inc(1) == 2 ? 0 : 1; }\n", "app.c": "int main(void) { return 0; }\n"}),
    "cpp": ("inc.cpp", "int inc(int x) { return x + 1; }\n",
            {"test_inc.cpp": "int inc(int);\nint main() { return inc(1) == 2 ? 0 : 1; }\n"}),
    "go": ("inc.go", "package inc\n\nfunc Inc(x int) int { return x + 1 }\n",
           {"go.mod": "module inc\n\ngo 1.22\n",
            "inc_test.go": "package inc\n\nimport \"testing\"\n\nfunc TestInc(t *testing.T) {\n\tif Inc(1) != 2 {\n\t\tt.Fatal(\"bad\")\n\t}\n}\n"}),
    "rust": ("src/lib.rs", "pub fn inc(x: i32) -> i32 { x + 1 }\n",
             {"Cargo.toml": '[package]\nname = "inc"\nversion = "0.1.0"\nedition = "2021"\n',
              "tests/inc.rs": "#[test]\nfn t() { assert_eq!(inc::inc(1), 2); }\n"}),
    "ruby": ("inc.rb", "def inc(x)\n  x + 1\nend\n",
             {"test_inc.rb": "require 'minitest/autorun'\nrequire 'inc'\nclass T < Minitest::Test\n  def test_inc; assert_equal 2, inc(1); end\nend\n"}),
    "php": ("inc.php", "<?php\nfunction inc(int $x): int { return $x + 1; }\n",
            {"IncTest.php": "<?php\nrequire_once 'inc.php';\nclass IncTest extends PHPUnit\\Framework\\TestCase { public function testInc(): void { $this->assertSame(2, inc(1)); } }\n"}),
    "perl": ("Inc.pm", "package Inc;\nuse strict;\nsub inc { my $x = shift; return $x + 1; }\n1;\n",
             {"t/inc.t": "use Test::More tests => 1;\nuse Inc;\nis(Inc::inc(1), 2);\n"}),
    "lua": ("inc.lua", "local M = {}\nfunction M.inc(x) return x + 1 end\nreturn M\n",
            {"test_inc.lua": "assert(require('inc').inc(1) == 2)\n"}),
    "bash": ("inc.sh", "inc() { echo $(( $1 + 1 )); }\n",
             {"test_inc.sh": ". ./inc.sh\n[ \"$(inc 1)\" = 2 ]\n"}),
    "swift": ("Inc.swift", "func inc(_ x: Int) -> Int { return x + 1 }\n",
              {"test_inc.swift": "import Foundation\nexit(inc(1) == 2 ? 0 : 1)\n"}),
    "dart": ("inc.dart", "int inc(int x) => x + 1;\n",
             {"test_inc.dart": "import 'inc.dart';\nvoid main() { if (inc(1) != 2) throw 'bad'; }\n"}),
    "r": ("inc.R", "inc <- function(x) x + 1\n", {"test_inc.R": "source('inc.R')\nstopifnot(inc(1) == 2)\n"}),
    "julia": ("inc.jl", "inc(x) = x + 1\n", {"test_inc.jl": "include(\"inc.jl\")\n@assert inc(1) == 2\n"}),
    "haskell": ("Inc.hs", "module Inc where\ninc :: Int -> Int\ninc x = x + 1\n",
                {"TestInc.hs": "import Inc\nmain :: IO ()\nmain = if inc 1 == 2 then return () else error \"bad\"\n"}),
    "ocaml": ("inc.ml", "let inc x = x + 1\n", {"test_inc.ml": "let () = assert (Inc.inc 1 = 2)\n"}),
    "erlang": ("inc.erl", "-module(inc).\n-export([inc/1]).\ninc(X) -> X + 1.\n",
               {"inc_tests.erl": "-module(inc_tests).\n-include_lib(\"eunit/include/eunit.hrl\").\ninc_test() -> ?assertEqual(2, inc:inc(1)).\n"}),
    "elixir": ("inc.ex", "defmodule Inc do\n  def inc(x), do: x + 1\nend\n",
               {"inc_test.exs": "ExUnit.start()\ndefmodule IncTest do\n  use ExUnit.Case\n  test \"inc\", do: assert Inc.inc(1) == 2\nend\n"}),
    "commonlisp": ("inc.lisp", "(defun inc (x) (- x -1 (- 0)))  ; x + 1\n", {}),  # replaced below
    "tcl": ("inc.tcl", "proc inc {x} { expr {$x + 1} }\n",
            {"test_inc.tcl": "source inc.tcl\nif {[inc 1] != 2} { exit 1 }\n"}),
    "cobol": ("INC.cbl",
              "       IDENTIFICATION DIVISION.\n       PROGRAM-ID. INC.\n       DATA DIVISION.\n       LINKAGE SECTION.\n"
              "       01 X PIC 9(4).\n       PROCEDURE DIVISION USING X.\n           COMPUTE X = X + 1.\n           GOBACK.\n",
              {"test_inc.cbl":
               "       IDENTIFICATION DIVISION.\n       PROGRAM-ID. TESTINC.\n       DATA DIVISION.\n       WORKING-STORAGE SECTION.\n"
               "       01 X PIC 9(4) VALUE 1.\n       PROCEDURE DIVISION.\n           CALL 'INC' USING X.\n"
               "           IF X NOT = 2 MOVE 1 TO RETURN-CODE.\n           STOP RUN.\n"}),
    "fortran": ("inc.f90", "module inc_mod\n  use kinds\ncontains\n  integer(ik) function inc(x)\n    integer(ik), intent(in) :: x\n    inc = x + 1\n  end function\nend module\n",
                {"kinds.f90": "module kinds\n  integer, parameter :: ik = 4\nend module\n",
                 "test_inc.f90": "program t\n  use inc_mod\n  if (inc(1) /= 2) stop 1\nend program\n"}),
    "pascal": ("incr.pas", "unit incr;\ninterface\nfunction Next(x: Integer): Integer;\nimplementation\nfunction Next(x: Integer): Integer;\nbegin\n  Next := x + 1;\nend;\nend.\n",
               {"test_incr.pas": "program t;\nuses incr;\nbegin\n  if Next(1) <> 2 then Halt(1);\nend.\n"}),
    "ada": ("inc.adb", "function Inc (X : Integer) return Integer is\nbegin\n   return X + 1;\nend Inc;\n",
            {"inc.ads": "function Inc (X : Integer) return Integer;\n",
             "test_inc.adb": "with Inc;\nprocedure Test_Inc is\nbegin\n   if Inc (1) /= 2 then\n      raise Program_Error;\n   end if;\nend Test_Inc;\n"}),
}
SAMPLES["commonlisp"] = (
    "inc.lisp", "(defun inc (x) (funcall (lambda (y) (+ y 1)) x))\n",
    {"test_inc.lisp": "(load \"inc.lisp\")\n(unless (= (inc 1) 2) (sb-ext:exit :code 1))\n"},
)

# How to break each: most languages reject an unbalanced bracket
BROKEN_SUFFIX = {
    "cobol": "           MOVEX 1 TO NOWHERE.\n", "vbnet": "Public Function (\n", "python": "def broken(:\n",
    "tcl": "proc broken {\n",
}


def wrong(language: str) -> str:
    code = SAMPLES[language][1]
    old, new = ("(+ y 1)", "(+ y 5)") if language == "commonlisp" else ("+ 1", "+ 5")
    assert code.count(old) == 1
    return code.replace(old, new)


def broken(language: str) -> str:
    if language == "pascal":  # anything after the final "end." is ignored
        return SAMPLES[language][1].replace("x + 1", "x + ")
    return SAMPLES[language][1] + BROKEN_SUFFIX.get(language, "\n(((\n")
