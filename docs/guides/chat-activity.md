# Make charts from a WhatsApp chat

See when a group writes and who writes most. The export of a chat goes in, and one
picture with three charts comes out: messages over time, by hour of the day and by
person. The numbers come along as a JSON file.

![Three charts of a made-up chat](chat-activity/example.png)

```sh
bin/cw run design.chart.chat-activity chat.txt --title "Sunday football" -o activity/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`. For a PNG, run
`bin/cw run vector.render.raster activity/chat.vector.svg -o activity.png`.

## Get the file

In WhatsApp, open the chat and its menu, choose **Export chat**, and then **Without
media**. If you get a ZIP, unzip it and use the text file inside, such as `_chat.txt`.

## Dates

Phones write dates in many ways, such as `31/12/2023, 21:15`, `12/31/23, 9:15 PM` or
`[31.12.23, 21:15:07]`. The whole chat is used to find out which number is the day.

When a short chat does not show that, it stops and asks, because a wrong guess would
move all messages to other months. Then say what you know:

```sh
bin/cw run design.chart.chat-activity chat.txt --date-order day-first -o activity/
```

The dates under the title show how the file was read. Have a look at them.

## Privacy

- What people wrote is never in the picture or in the JSON. Only messages are counted.
- `--names hide` writes Person 1, Person 2 and so on. Do this before you show the
  charts to others, and ask the group first. Without it, the phone numbers of people
  who are not in your contacts can be seen too.

## Good to know

- Times are those of the phone that made the export.
- A photo, a sticker and a deleted message count as one message. Notes such as "Sara
  added Omar" do not count.
- Long chats get a column for each week, and then for each month. Choose with `--group`.
- The ten people who write most are shown, and the others are added up. Change this with
  `--people 20`.
- Emoji that the font does not have are left out of names. Names in Hindi, Chinese and
  some other scripts need a font: `--font NotoSansDevanagari.ttf`.
- If the time has a word for morning or evening that is not known, it stops. Set the
  phone to the 24-hour clock, and export the chat again.
