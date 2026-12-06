# Coding standard (flight core, C)

MISRA-C-inspired, **not** MISRA-certified. Enforced mechanically where possible.

1. C11, no compiler extensions. Built with `-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wstrict-prototypes -Wmissing-prototypes -Werror`.
2. No dynamic memory in `flight/c/src` (test `test_flight_core_has_no_dynamic_memory`); all buffers statically sized, capacities named by macros.
3. Every function returning a status is checked by callers; public functions validate pointer/size arguments and return `opc_status_t`.
4. No recursion, bounded loops, no `goto`, single exit preferred, `else` branch (or comment) after every `else if` chain.
5. Fixed-width integer types for all protocol fields; explicit casts for narrowing conversions.
6. Tests: unit + fuzz in C, ASan/UBSan, valgrind, cppcheck (`make -C flight/c test sanitize valgrind cppcheck`).
7. Rust: `#![forbid(unsafe_code)]` in codec and store; `unsafe` only in the FFI shim with documented safety contracts; no external crates.
8. C++ kernels: C ABI only, no exceptions across the boundary, strict warnings, ASan/UBSan, cppcheck.
9. Python is the *reference model*: native components must reproduce it (cross-validation tests) before replacing it.
