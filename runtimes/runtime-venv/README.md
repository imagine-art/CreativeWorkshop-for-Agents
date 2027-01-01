# Provider process limits

By default, a provider call can run as long as it needs. For unattended runs, set `CW_PROVIDER_TIMEOUT` in the environment of the CLI or MCP server to a whole number of seconds.

```sh
CW_PROVIDER_TIMEOUT=120 bin/cw run image.adjust.invert examples/landscape.png
```

The limit applies separately to each provider call. A batch of ten files gets a fresh deadline for each call. Environment setup and downloads are outside the limit. On timeout the runtime stops the provider and its child processes and reports `runtime.timeout`. Set the variable to `0` or remove it to disable the limit.

## Network access

A provider whose manifest says `network: none` (the default) runs without network access where the system can enforce it:

| System | How |
|---|---|
| macOS | `sandbox-exec` |
| Linux | a new, empty network namespace made with util-linux `unshare`. Ordinary users also get a user namespace that keeps their user id. |
| Windows | not enforced |

Some Linux systems forbid unprivileged user namespaces, for example Ubuntu 24.04 with its default AppArmor setting, and many containers. There the provider runs as it did before, with the network. Choose the behaviour with `CW_NETWORK_SANDBOX`:

| Value | Meaning |
|---|---|
| `auto` (default) | block the network where possible |
| `require` | fail with `runtime.no-sandbox` where it is not possible |
| `off` | never block the network |

```sh
CW_NETWORK_SANDBOX=require bin/cw run image.adjust.invert examples/landscape.png
```

On Linux the block also changes what a tool can reach on this computer, because its namespace is separate:

| Local connection | Inside the namespace |
|---|---|
| A service on this computer at `127.0.0.1` or `localhost` | not reachable |
| The tool's own `127.0.0.1`, for example to talk to a helper it starts | does not work: the loopback interface is down |
| An abstract Unix socket made outside the namespace | not reachable |
| A Unix socket file, or pipes to a child process | work as before |

A tool that needs a local connection must declare a network other than `none`.

Downloads during setup are not affected: the block applies only while a tool runs.
