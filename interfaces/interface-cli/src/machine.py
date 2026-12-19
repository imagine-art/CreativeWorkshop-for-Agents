"""interface@1: the `cw` command line. Five verbs: search · describe · plan · run · inspect."""
import difflib
import json
import os
import shutil
import sys
import time

import yaml

HELP = """{b}cw{r} · CreativeWorkshop

  {b}search{r}   [words] [--in Type] [--out Type]     find blocks
  {b}describe{r} <block>                             what it does, its inputs and settings
  {b}plan{r}     <block|recipe.yaml> <files…>         what will happen, before it happens
  {b}run{r}      <block|recipe.yaml> <files…> [-o path] [--setting value …]
  {b}inspect{r}  <file>                              a file's properties

{d}you never need to know which tool does the work. if you're curious:{r}
  --explain        show which tool did each step, its version and license
  -o path          a named file is replaced. Generated names are numbered on conflicts.
  {b}add{r} <tool>       prepare a tool's environment ahead of time

{d}examples{r}
  cw run image.adjust.invert photo.png
  cw run image.geometry.scale photo.png --factor 3 -o big.png
  cw run recipes/image/effect/negative-glow.yaml photos/*.png -o out/
"""


class CLI:
    def __init__(self, pipeline, registry, runtime):
        self.pipeline, self.registry, self.runtime = pipeline, registry, runtime
        color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
        self.c = {k: (v if color else "") for k, v in
                  dict(b="\033[1m", d="\033[2m", r="\033[0m", g="\033[32m", red="\033[31m",
                       y="\033[33m", cy="\033[36m", m="\033[35m").items()}

    def main(self, argv):
        if not argv or argv[0] in ("-h", "--help", "help"):
            print(HELP.format(**self.c))
            return 0
        verb, args = argv[0], argv[1:]
        handler = getattr(self, f"cmd_{verb}", None)
        if handler is None:
            return self._fail({"code": "cli.unknown-verb", "message": f"unknown command {verb!r}",
                               "fix": "use one of: search, describe, plan, run, inspect, add"})
        try:
            return handler(*_parse(args, self.registry)) or 0
        except Exception as exc:
            if hasattr(exc, "error"):
                return self._fail(exc.error)
            raise

    # ------------------------------------------------------------ verbs

    def cmd_search(self, words, options):
        found = self.registry.search(" ".join(words), options.get("in"), options.get("out"))
        if not found:
            print(f"{self.c['d']}no blocks match{self.c['r']}")
            return 1
        width = max(len(b["id"]) for b in found)
        for b in found:
            io = f"{_primary(b['inputs'])} → {_primary(b['outputs'])}"
            print(f"  {self.c['b']}{b['id']:<{width}}{self.c['r']}  {self.c['m']}L{b['level']}{self.c['r']}  "
                  f"{self.c['cy']}{io:<16}{self.c['r']}  {self.c['d']}{b['summary']}{self.c['r']}")
        print(f"\n{self.c['d']}{len(found)} blocks · cw describe <block> for details{self.c['r']}")

    def cmd_describe(self, words, options):
        if len(words) != 1:
            return self._fail({"code": "cli.usage", "message": "describe takes one block", "fix": "cw describe image.adjust.invert"})
        b = self.registry.block(words[0])
        if b is None:
            close = difflib.get_close_matches(words[0], [x["id"] for x in self.registry.blocks()], n=3, cutoff=0.6)
            return self._fail({"code": "block.unknown", "message": f"there is no block called {words[0]}",
                               "fix": f"did you mean {' or '.join(close)}?" if close else "try: cw search <words>"})
        c = self.c
        kind = "atom" if b["level"] == 1 else "recipe"
        print(f"{c['b']}{b['id']}{c['r']}@{b['version'].split('.')[0]}  {c['m']}level {b['level']} · {kind}{c['r']}")
        print(f"{b['summary']}\n")
        for direction, ports in (("in ", b["inputs"]), ("out", b["outputs"])):
            for name, port in ports.items():
                print(f"  {c['d']}{direction}{c['r']}  {name:<10} {c['cy']}{port['type']}{c['r']}"
                      f"{'  ' + c['d'] + '(primary)' + c['r'] if port.get('primary') else ''}")
        if b["settings"]:
            print(f"\n  {c['b']}settings{c['r']}")
            for name, rule in b["settings"].items():
                bounds = f"{rule['minimum']}–{rule['maximum']}" if "minimum" in rule else ", ".join(map(str, rule.get("enum", [])))
                default = f"default {rule['default']}" if "default" in rule else "optional"
                print(f"    {name:<9} {c['cy']}{rule.get('type', ''):<8}{c['r']} {bounds:<24} {c['d']}{default:<14} {rule.get('description', '')}{c['r']}")
        providers = [i for i in b["implementations"] if i["kind"] == "provider"]
        recipe = next((i for i in b["implementations"] if i["kind"] == "recipe"), None)
        if recipe and not options.get("explain"):
            print(f"\n  {c['b']}made of{c['r']}")
            for item in recipe["steps"]:
                name, settings = (item, {}) if isinstance(item, str) else next(iter(item.items()))
                extra = f": {_flow(settings)}" if settings else ""
                print(f"    {c['d']}-{c['r']} {name}{c['d']}{extra}{c['r']}")
        if not options.get("explain"):
            ready = f"{c['g']}● ready{c['r']}" if b["implementations"] else f"{c['y']}○ not available yet{c['r']}"
            print(f"\n  {ready}  {c['d']}--explain to see what does it{c['r']}")
        print(f"\n  {c['b']}implemented by{c['r']}" if options.get("explain") else "", end="\n" if options.get("explain") else "")
        for impl in b["implementations"] if options.get("explain") else []:
            if impl["kind"] == "provider":
                up = impl["manifest"].get("upstream", {})
                print(f"    {c['g']}●{c['r']} {impl['machine']} {impl['version']}  {c['d']}{up.get('repo', '')} "
                      f"· {up.get('version', '')} · {up.get('license', '')} · {impl['status']}{c['r']}")
            else:
                print(f"    {c['g']}●{c['r']} recipe {os.path.relpath(impl['path'])}")
                for item in impl["steps"]:
                    name, settings = (item, {}) if isinstance(item, str) else next(iter(item.items()))
                    extra = f": {json.dumps(settings)}" if settings else ""
                    print(f"        {c['d']}-{c['r']} {name}{c['d']}{extra}{c['r']}")
        short = b["id"].split(".", 1)[1]
        example = {n: r["default"] for n, r in b["settings"].items() if "default" in r}
        print(f"\n  {c['d']}in a chain:{c['r']}  - {short}{': ' + _flow(example) if example else ''}")

    def cmd_plan(self, words, options):
        target, files = self._target(words)
        explain = options.get("explain")
        plan = self.pipeline.plan(target, files, options.get("settings"), _constraints(options))
        c = self.c
        print(f"{c['b']}{plan['recipe']}{c['r']}  {c['cy']}{plan['input']} → {plan['output']}{c['r']}"
              f"  {c['d']}{_plural(plan['files'], 'file')}{c['r']}")
        licenses, last_parent = set(), None
        for i, step in enumerate(plan["steps"], start=1):
            last_parent = self._parent_line(step, last_parent)
            branch = "└─" if i == len(plan["steps"]) else "├─"
            state = f"{c['g']}cached{c['r']}" if step["cached"] else f"{c['y']}will run{c['r']}"
            name = "   " * step["depth"] + f"{step['block_id']}@{step['version'].split('.')[0]}"
            tool = f"{c['d']}→ {step['provider']} {step['upstream_version']:<9}{c['r']}" if explain else ""
            print(f"{branch} {i:>2}  {name:<32} {c['d']}{_settings(step['settings']):<24}{c['r']} {tool}{state}")
            licenses.add(self._license(step))
        if explain:
            print(f"{c['d']}licenses  {' · '.join(sorted(l for l in licenses if l))}{c['r']}")

    def cmd_run(self, words, options):
        target, files = self._target(words)
        c, started, counts = self.c, time.monotonic(), {"steps": 0, "cached": 0}
        state = {"source": None, "parent": None}

        def on_step(source, step):
            if source != state["source"]:
                state["source"], state["parent"] = source, None
                print(f"{c['b']}{os.path.basename(source)}{c['r']}")
            state["parent"] = self._parent_line(step, state["parent"])
            counts["steps"] += 1
            counts["cached"] += step["cached"]
            timing = f"{c['g']}cached{c['r']}" if step["cached"] else f"{step['seconds']:.2f}s"
            name = "   " * step["depth"] + step["block_id"]
            tool = f"  {c['d']}· {step['provider']} {step['upstream_version']}{c['r']}" if options.get("explain") else ""
            print(f" {c['g']}✓{c['r']} {step['index']:>2}  {name:<32} "
                  f"{c['d']}{_settings(step['settings']):<24}{c['r']} {timing:>6}{tool}")

        results = self.pipeline.run(target, files, options.get("settings"), on_step, _constraints(options))
        try:
            written = [self._write(r, target, options.get("output"), len(results)) for r in results]
        except OSError as exc:
            raise _error("output.write-failed", str(exc), "choose a writable output path with -o")
        for path in written:
            print(f"{c['g']}→{c['r']} {path}")
        print(f"{c['d']}done in {time.monotonic() - started:.2f}s · {_plural(counts['steps'], 'step')} · {counts['cached']} cached{c['r']}")

    def cmd_inspect(self, words, options):
        if len(words) != 1:
            return self._fail({"code": "cli.usage", "message": "inspect takes one file", "fix": "cw inspect photo.png"})
        kind = self.registry.type_for_file(words[0])
        home = (self.registry.media_type(kind) or {}).get("home")
        block = self.registry.block(f"{home}.analyze.properties") if home else None
        if block is None:
            return self._fail({"code": "inspect.unsupported", "message": f"no way to inspect {kind or 'this file type'} yet",
                               "fix": "add a provider with an <domain>.analyze.properties binding"})
        result = self.pipeline.run(block["id"], words)[0]   # inspect is just a block
        with open(result["output"]["path"], encoding="utf-8") as f:
            props = json.load(f)
        c = self.c
        print(f"{c['b']}{os.path.basename(words[0])}{c['r']}  {c['cy']}{kind}{c['r']}")
        for key, value in props.items():
            print(f"  {key:<14} {value}")

    def cmd_add(self, words, options):
        providers = {i["machine"]: i for b in self.registry.blocks() for i in b["implementations"] if i["kind"] == "provider"}
        for name in words:
            if name not in providers:
                return self._fail({"code": "tool.unknown", "message": f"no tool called {name}",
                                   "fix": "available: " + ", ".join(sorted(providers))})
            print(f"preparing {name} …")
            self.runtime.ensure(providers[name])
            print(f"{self.c['g']}✓{self.c['r']} {name} ready")

    # ------------------------------------------------------------ helpers

    def _target(self, words):
        if not words:
            raise _error("cli.usage", "say what to run", "cw run <block|recipe.yaml> <files…>")
        return words[0], words[1:]

    def _write(self, result, target, output, count):
        ref, source = result["output"], result["input"]
        stem = os.path.splitext(os.path.basename(source))[0]
        if output and count == 1 and not output.endswith((os.sep, "/")) and not os.path.isdir(output):
            return shutil.copyfile(ref["path"], output)
        folder = output or os.path.dirname(source)
        if output:
            os.makedirs(folder, exist_ok=True)
        target = os.path.basename(target)
        name = os.path.splitext(target)[0] if target.endswith((".yaml", ".yml")) else target.rsplit(".", 1)[-1]
        ext = "jpg" if ref["format"] == "jpeg" else ref["format"]
        dest, n = os.path.join(folder, f"{stem}.{name}.{ext}"), 1
        while True:
            try:
                dst = open(dest, "xb")
            except FileExistsError:
                n += 1
                dest = os.path.join(folder, f"{stem}.{name}.{n}.{ext}")
                continue
            try:
                with dst, open(ref["path"], "rb") as src:
                    shutil.copyfileobj(src, dst)
            except OSError:
                os.remove(dest)
                raise
            return dest

    def _parent_line(self, step, last_parent):
        if step["depth"] > 0 and step["parent"] != last_parent:
            pad = "   " * (step["depth"] - 1)
            print(f"       {pad}{self.c['m']}↳ {step['parent'].split(' › ')[-1]}{self.c['r']}")
        return step["parent"]

    def _license(self, step):
        block = self.registry.block(step["block_id"])
        for impl in block["implementations"]:
            if impl.get("machine") == step["provider"]:
                return impl["manifest"].get("upstream", {}).get("license")

    def _fail(self, error):
        c = self.c
        where = f"   {c['d']}{error['where']}{c['r']}" if error.get("where") else ""
        print(f"{c['red']}✗ {error['code']}{c['r']}{where}", file=sys.stderr)
        print(f"  {error['message']}", file=sys.stderr)
        if error.get("fix"):
            print(f"  {c['d']}fix:{c['r']} {error['fix']}", file=sys.stderr)
        return 1


def _parse(args, registry):
    words, options, settings, i = [], {}, {}, 0
    while i < len(args):
        arg = args[i]
        if arg == "--explain":
            options["explain"], i = True, i + 1
        elif (arg == "-o" or arg.startswith("--")) and i + 1 == len(args):
            raise _error("cli.usage", f"{arg} needs a value", f"add a value after {arg}")
        elif arg in ("-o", "--output"):
            options["output"], i = args[i + 1], i + 2
        elif arg in ("--in", "--out"):
            options[arg[2:]], i = args[i + 1], i + 2
        elif arg.startswith("--"):
            settings[arg[2:].replace("-", "_")], i = args[i + 1], i + 2
        else:
            words.append(arg)
            i += 1
    block = registry.block(words[0]) if words and settings else None
    for name, value in settings.items():
        if block and block["settings"].get(name, {}).get("type") != "string":
            try:
                settings[name] = yaml.safe_load(value)
            except yaml.YAMLError:
                raise _error("setting.invalid", f"invalid value for {name}", "check the setting with cw describe")
    options["settings"] = settings
    return words, options


def _constraints(options):
    return {}


def _primary(ports):
    for port in ports.values():
        if port.get("primary"):
            return port["type"]
    return next(iter(ports.values()))["type"]


def _settings(settings):
    return " ".join(f"{k}={v}" for k, v in settings.items())


def _plural(count, word):
    return f"{count} {word}{'' if count == 1 else 's'}"


def _flow(settings):
    return "{ " + ", ".join(f"{k}: {v}" for k, v in settings.items()) + " }"


def _error(code, message, fix):
    exc = RuntimeError(message)
    exc.error = {"code": code, "message": message, "fix": fix}
    return exc


def create(config, deps):
    return CLI(deps["pipeline"], deps["registry"], deps["runtime"])
