# Make a relative depth map

Estimate the relative depth of a photograph with the Depth Anything V2 Small checkpoint. Try the sample image included with the project.

```powershell
.\bin\cw.cmd run image.analyze.depth conformance\fixtures\image\landscape.png -o out\depth.png
```

The result is an 8-bit grayscale PNG with the same display orientation and dimensions as the input. The pixel values are a normalized, per-image **relative depth estimate**. They are useful for visual effects such as 2.5D parallax and depth-aware compositing, and do not represent distances in metres.

The provider runs inference on the CPU and loads its pinned model files locally. The first setup downloads the approximately 99 MB model checkpoint, about 180 MB for splitting pictures into objects, which shares this provider, and their small configuration files. It also installs the CPU PyTorch and Transformers dependencies. Run `bin\cw add transformers` while connected to the internet to prepare the environment before using it offline.

Only `depth-anything/Depth-Anything-V2-Small-hf` is used. Its model card declares Apache-2.0. The Base and Large checkpoints are deliberately excluded because their weights carry CC-BY-NC terms.
