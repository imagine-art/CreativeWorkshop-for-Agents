# Make a storyboard

`document.generate.storyboard` turns a ZIP of pictures and a shot list into a storyboard PDF. The pictures can be
sketches, photos from a location or pictures you generated.

```bash
bin/cw run document.generate.storyboard panels.zip --shots shots.csv --title "A Day on the River" -o storyboard.pdf
bin/cw run document.generate.storyboard panels.zip --shots shots.csv --layout list --orientation portrait -o storyboard.pdf
```

## The shot list

A CSV with one row for each shot, for example from Excel or Google Sheets:

```text
scene,shot,picture,action,dialogue,camera,seconds
1,1,panel1.png,The harbour at dawn.,,"Wide, slow push in",4
1,2,panel2.png,Sara walks into the frame.,SARA: Ready?,Medium,2.5
1,3,,Title card,,,3
```

- `picture` is the name of a file in the ZIP, with or without its ending. An empty cell leaves an empty frame to draw in.
- Without a `picture` column the pictures are used in the order of their names, 2 before 10. There must then be as many
  pictures as shots.
- `seconds` can be `3`, `2.5` or `1:05`. When every shot has a length, each one shows when it starts and ends, and the
  top of the page shows the running time.
- Every other column, such as `camera`, `sound` or `lens`, is printed below the picture under its own name.
- Headings such as `image`, `description` and `duration` are understood too. The columns can stand in any order.
  A `time` column next to a `duration` is taken as the start of the shot and printed as it is.

Without a shot list, the pictures are only numbered.

## Good to know

- `--columns 2` makes larger pictures. `--layout list` puts the notes beside the picture, which is better for long notes.
- `--frame "2.39:1"` sets the shape of the frames. Pictures of another shape are shown whole, or cropped with
  `--picture_fit fill`.
- A shot stays on one page, unless its notes are longer than a page.
- The run stops with the row number when a picture is not in the ZIP or a length cannot be read. Pictures that no row
  uses are listed in `notes` of the result.
- Other scripts than Latin use a font from your computer. A letter that no font has is printed as an empty box.
