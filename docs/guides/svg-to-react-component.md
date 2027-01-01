# Turn an SVG into a React component

```sh
bin/cw run vector.convert.react-component arrow-left.svg -o arrow-left.zip
bin/cw run vector.convert.react-component arrow-left.svg --typescript false --component_name HomeIcon -o home-icon.zip
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The ZIP holds one file: `Icon.tsx`, or `ArrowLeft.tsx` when you pass `--component_name ArrowLeft`. Put it in your
project and use it like any other component:

```tsx
import ArrowLeft from "./ArrowLeft";

<ArrowLeft width={16} height={16} className="menu-icon" />
```

The SVG is cleaned up first: editor data, comments and unused clutter go, and numbers are rounded.
Then it is written as JSX. `class` becomes `className`, `for` becomes `htmlFor`, names such as
`stroke-width` become `strokeWidth`, and `xlink:href` becomes `xlinkHref`. `data-*` and `aria-*`
stay as they are. An inline `style` becomes a style object. The outer `<svg>` passes on `{...props}`,
so width, height, colour and event props from your code reach it.

## Settings

| Setting | Default | What it changes |
| --- | --- | --- |
| `typescript` | `true` | Writes a TypeScript file (`.tsx`). Turn it off for JavaScript (`.jsx`). |
| `component_name` | empty | Name of the component. Empty gives `Icon`. It is written in PascalCase, and a name that starts with a digit or is a reserved word gets a safe prefix or suffix. |
| `current_color` | `false` | Paints fills and strokes in the text colour of the page, so an icon follows the colour around it. `none` and gradients stay as they are. |
| `size` | `0` | Width and height of the component in pixels. `0` keeps the size written in the SVG. |

## Limits

- An SVG with a `<script>`, an event handler such as `onclick`, or a `javascript:` link is refused, so that no code from the file ends up in your component.
- A file that is not readable SVG, or that declares XML entities, is refused with a message that says what to change.
- Style sheets inside the SVG are kept as text. Animation elements are kept.
