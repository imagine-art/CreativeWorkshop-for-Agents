# RFC 0011: Let a tool read only its own input files

- **Status:** proposed
- **Affects:** `runtime@1`, `executor@1`, `pipeline@1` (how files named in settings reach a tool)

## Problem

A tool runs under the user's account and can read every file that account can read. A crafted input can use this to copy a private file into the result. Three published advisories describe it in three different tools:

- [GHSA-jc7r-mrf5-vfp4](https://github.com/imagine-art/CreativeWorkshop-for-Agents/security/advisories/GHSA-jc7r-mrf5-vfp4): an SVG names a picture elsewhere on the disk
- [GHSA-cc59-5ffx-jq59](https://github.com/imagine-art/CreativeWorkshop-for-Agents/security/advisories/GHSA-cc59-5ffx-jq59): a 3D model names a texture outside its folder
- [GHSA-cgj8-wv6g-v7c5](https://github.com/imagine-art/CreativeWorkshop-for-Agents/security/advisories/GHSA-cgj8-wv6g-v7c5): a colour setting makes FFmpeg read a local file

Each one needs its own fix in its own adapter, and every new tool can bring the problem back. `docs/ARCHITECTURE.md` (section 13) already describes a sandbox with read-only inputs, but no runtime provides it.

## Proposal

The runtime limits what a tool process can read. The limit is set before the tool starts and also covers the programs it starts.

**What a tool can read**

- the files of the current call
- its own working folder: inputs, output and temporary files
- its environment (`.cw/envs/<tool>`, with its models and fonts), its provider folder and the Python installation behind it
- system libraries, system fonts and the few system settings that programs need to start

Everything else is refused, including the home folder, other projects and the rest of the store.

**How the files of a call get there**

One process serves many calls, and its limit cannot be widened later. So each process gets one private folder when it starts:

1. Before a call, the executor copies the input files to that folder.
2. The tool receives those paths. Its output folder and temporary folder are inside the private folder too.
3. After the call, the files are removed, so the next call cannot read them.

Files are always copied and never linked. With a hard link, a tool that changes its input also changes the stored file, and later runs would use the changed file. With copies the outcome is the same on every disk.

Some utilities take a file as a setting, such as `mask_path`, `lut_path`, `reference` or `extra_images`. The pipeline already finds these files. It passes the list on, and they are placed in the folder in the same way.

**When a call is cancelled or cleanup fails**

A tool process is only used again after its last call ended normally and the files of that call are gone. In every other case the process is stopped, and the next call starts a new one with a new, empty folder. The new process cannot read the old folder.

| What happens | The call | The tool process | The files of the call |
|---|---|---|---|
| The call succeeds or the tool reports an error | returns the result or the error | stays for the next call | removed |
| The call is cancelled | no result is stored | stopped | removed |
| The tool crashes or runs out of time | returns an error, as today | stopped, as today | removed |
| The files cannot be removed | keeps its result, which is already stored | stopped | tried once more when the process ends. What is still left stays in `.cw/work`, where no later tool can read it. |

A tool that changes its inputs changes only its own copies, so the original and the stored files stay as they were. Temporary files that a tool itself leaves behind are removed when its process ends.

**How it is enforced**

| System | How |
|---|---|
| Linux 5.19 or newer | Landlock, a part of the kernel. It needs no root and no user namespaces. |
| macOS | not in the first version. `sandbox-exec`, which already blocks the network, can also limit files, but the rules need testing on a Mac. |
| Windows | not enforced yet, see Alternatives |

`CW_FILE_SANDBOX` chooses the behaviour: `auto` (default) limits reads where the system can, `require` refuses to run a tool where it cannot, and `off` disables the limit.

## Compatibility

- No contract, recipe or setting changes. Cache keys stay the same.
- An adapter that reads a file it was not given stops working. It has to declare that file as an input, or in `runtime.files`.
- On macOS, Windows and older Linux kernels, tools run as they do today.
- With the limit on, a tool's home folder is a folder inside its environment, so caches still stay between runs. Fonts installed only for one user are not found there.
- Files in the allowed system folders stay readable. The limit covers the contents of files and lists of folders. A tool can still find out whether a path exists.
- Network settings of the system are not readable, so a tool cannot look up web addresses. All tools here declare `network: none`.
- Graphics cards and shared memory (`/dev/shm`) are closed too. All tools here run on the processor and none needs them. A future GPU tool would need its device added to the list.
- A file named in a setting, such as the private key for `media.provenance.sign`, is copied to the private folder and removed after the call.
- Copying takes time and space: about one second per GiB in my test. The store already copies every new input and result once.
- This proposal limits reading only. Limiting where a tool can write can follow in the same way.
- [#1000](https://github.com/imagine-art/CreativeWorkshop-for-Agents/pull/1000) blocks the network on Linux and changes the same part of the runtime. The two are independent and can be used together.
- [#1303](https://github.com/imagine-art/CreativeWorkshop-for-Agents/pull/1303) stores a 3D model together with the files it links to. If both are accepted, the executor places those files next to the model.

## Alternatives

- **Keep fixing each adapter.** Still useful, because an adapter can explain what is wrong with the file. But one missed case is enough, and there are more than 60 tools.
- **Allow the whole store.** Simpler, but a tool could read every earlier input and result, including decrypted files.
- **Link the files and copy only when that fails.** Faster for large files, but a tool could then change stored files on one disk and not on another.
- **Start a new process for every call.** The limit could then name the exact files, but tools that load a model would load it again each time.
- **`bwrap` or containers on Linux.** Both can hide files, but `bwrap` is an extra program and needs user namespaces, which some systems forbid. Containers are a separate runtime.
- **AppContainer on Windows.** It can limit reads, but it needs permission changes on every folder a tool uses. That deserves its own proposal.

## Acceptance checks

- On Linux, a test tool cannot read a file in the home folder, a file in another project or another object in the store. A program started by the tool cannot either.
- In a second call to the same process, the tool cannot read the input of the first call.
- Cancel a call that has several input files and overwrites them, then run a second call. The second call finds only its own files, and the original and stored files are unchanged.
- When the files of a call cannot be removed, the call keeps its result, and the next call cannot read those files.
- A link inside an input that leads to a file outside the folder is refused.
- Files given through settings still work, one at a time and as a list.
- The conformance suite, which runs every tool through the engine, passes with the limit on.
- `require` stops with a clear error where the limit is not available. `off` behaves as today.
