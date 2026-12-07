# Security Policy

## Reporting a Vulnerability

If you discover a security issue in Forge Ultimate (such as memory-safety bugs when parsing untrusted `.glb`, `.fbx`, `.vox`, or `.safetensors` files, path traversal in bundle exports, or command/shader injection), please **do not open a public issue**.

Instead, report it privately via GitHub Security Advisories (*Security → Advisories → Report a vulnerability*) on the repository with:
- A minimal reproduction file or command
- Platform, compiler, and commit SHA
- Observed impact (crash, out-of-bounds read/write, unexpected file write)

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.
