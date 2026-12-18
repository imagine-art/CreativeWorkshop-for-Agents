# RFC 0001 · Require explicit PDF credentials

- **Status** proposed
- **Affects** `document.pdf.encrypt` and `document.pdf.decrypt`

## Problem

Running `cw run document.pdf.encrypt report.pdf` succeeds without a password. The resulting file opens with the example password printed by `cw describe`. Supplying only the user password still leaves the owner password at its published default.

## Proposal

Require nonempty `user_password` and `owner_password` for encryption and a nonempty `password` for decryption. Remove the fallback passwords from the contracts and provider. A plan with missing credentials should name the missing settings and stop before it reads or stores the input.

Let a CLI user supply credentials through a hidden terminal prompt. In an unattended run, accept a reference to a named environment variable and resolve it in the host process. An absent variable should fail the request. Keep values out of recipe examples, plans, progress and errors.

Document that the PDF executable can still receive passwords as arguments and that the content store retains plaintext inputs and decrypted results. Reading a password from a prompt only keeps it out of shell history.

## Compatibility

Treat this as a breaking change. Keep the existing setting names and publish the migration steps before switching the default major version. Recipes that already supply both passwords can keep them. Anyone opening a file created with the old defaults can supply the old password explicitly.

Conformance should generate credentials per run and check an encrypt/decrypt round trip. Also check that a missing owner password fails and that no credential appears in the recorded steps.

## Alternatives

A warning leaves unattended jobs producing files with public credentials. Generating both passwords automatically would require a way to deliver and recover them. Requiring callers to supply them keeps that responsibility with the caller.
