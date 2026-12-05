"""A persistent Python REPL that speaks JSON lines: one request per line on stdin, one reply per line on stdout.

Runs inside the sandbox, on the standard library only. Request: {"code": str, "timeout": seconds}.
Reply: {"output": str, "error": bool}. Names, imports and objects persist between requests. The value of
a final expression is echoed as an interactive session would echo it. The code's own stdin is empty, so
input() raises instead of waiting, and a request that runs past its timeout is interrupted.
"""

import ast
import contextlib
import io
import json
import os
import signal
import sys
import traceback

HEAD_CHARS = 2200
TAIL_CHARS = 800


class RequestTimeout(BaseException):
    pass


def on_alarm(signum, frame):
    raise RequestTimeout()


def clip(text):
    if len(text) <= HEAD_CHARS + TAIL_CHARS:
        return text
    omitted = len(text) - HEAD_CHARS - TAIL_CHARS
    return text[:HEAD_CHARS] + f"\n[... {omitted} characters omitted ...]\n" + text[-TAIL_CHARS:]


def run(code, scope, timeout):
    buffer = io.StringIO()
    failed = False
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            try:
                tree = ast.parse(code, "<repl>")
                last = tree.body[-1] if tree.body and isinstance(tree.body[-1], ast.Expr) else None
                if last is not None:
                    tree.body.pop()
                exec(compile(tree, "<repl>", "exec"), scope)
                if last is not None:
                    value = eval(compile(ast.Expression(last.value), "<repl>", "eval"), scope)
                    if value is not None:
                        print(repr(value))
            except RequestTimeout:
                failed = True
                print(f"TimeoutError: the code ran longer than {timeout:g} seconds and was interrupted")
            except SystemExit:
                failed = True
                print("SystemExit: the REPL stays open; exit() has no effect here")
            except BaseException:
                failed = True
                kind, value, trace = sys.exc_info()
                # Keep the frames of the code itself and of what it called, not this file's or ast's.
                frames = [] if isinstance(value, SyntaxError) and value.filename == "<repl>" else traceback.extract_tb(trace)[1:]
                if frames:
                    print("Traceback (most recent call last):")
                    print("".join(traceback.format_list(frames)), end="")
                print("".join(traceback.format_exception_only(kind, value)), end="")
    except RequestTimeout:
        failed = True
        buffer.write(f"\nTimeoutError: the code ran longer than {timeout:g} seconds and was interrupted\n")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return clip(buffer.getvalue()), failed


def main():
    requests = os.fdopen(os.dup(0), "r", encoding="utf-8")
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8")
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    os.dup2(null, 1)
    os.dup2(null, 2)
    sys.stdin = open(os.devnull)
    signal.signal(signal.SIGALRM, on_alarm)
    scope = {"__name__": "__main__", "__builtins__": __builtins__}
    replies.write(json.dumps({"ready": True}) + "\n")
    replies.flush()
    for line in requests:
        try:
            request = json.loads(line)
            output, failed = run(request["code"], scope, float(request.get("timeout", 10)))
        except RequestTimeout:
            output, failed = "TimeoutError: interrupted", True
        except Exception as error:  # a malformed request, never the code's own failure
            output, failed = f"REPL protocol error: {error}", True
        replies.write(json.dumps({"output": output, "error": failed}) + "\n")
        replies.flush()


if __name__ == "__main__":
    main()
