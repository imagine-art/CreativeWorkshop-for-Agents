# Provider process limits

By default, a provider call can run as long as it needs. For unattended runs, set `CW_PROVIDER_TIMEOUT` in the environment of the CLI or MCP server to a whole number of seconds.

```sh
CW_PROVIDER_TIMEOUT=120 bin/cw run image.adjust.invert examples/landscape.png
```

The limit applies separately to each provider call. A batch of ten files gets a fresh deadline for each call. Environment setup and downloads are outside the limit. On timeout the runtime stops the provider and its child processes and reports `runtime.timeout`. Set the variable to `0` or remove it to disable the limit.
