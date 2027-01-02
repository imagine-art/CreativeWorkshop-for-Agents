# Hide private text in a screenshot

`image.privacy.hide-text` finds emails, phone numbers, ID card numbers, bank card numbers and bank account numbers in a screenshot and covers them in solid black. It works on your computer and sends the picture nowhere.

```sh
bin/cw run image.privacy.hide-text chat.png -o chat-hidden.png
bin/cw run image.privacy.hide-text chat.png --emails false --cards false -o chat-hidden.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

**Always look at the result before you share it.** Reading text from a picture is not perfect, so something can be missed.

It tells you how many of each kind it hid, never the text itself. A number that shows twice counts twice. If it finds nothing, the picture comes back looking the same, with a message that says so.

| Setting | Covers |
|---|---|
| `emails` | addresses such as `sana.demo@example.com`, also written as `sana [at] example [dot] com` |
| `phones` | Pakistani numbers such as `0300-1234567`, `042-35761234` and `+92 300 1234567`, numbers with any other country code, and forms such as `(555) 010-1234` |
| `id_numbers` | numbers in the form of a Pakistani CNIC, such as `35202-1234567-1`, also without the dashes |
| `cards` | bank card numbers of 14 to 18 digits |
| `bank_accounts` | international bank account numbers (IBAN), such as `PK36 SCBL 0000 0011 2345 6702` |

All of them are on unless you switch them off. A number or an email may continue on the next line.

## Why black and not blur

Blurred text can sometimes be worked out again. Here the pixels are replaced, so nothing is left under the black. The new PNG also leaves out the location, the comments and the small preview that a file can store.

## What it misses

- Names, home addresses, passwords, codes sent by message, bank account numbers that are not an IBAN, and QR codes. It does not look for them.
- Numbers written in Urdu or Arabic digits, such as ۰۳۰۰, because the text reader does not know them.
- The first part of an email address that starts on the line above, when that part has no dot, dash or underscore in it.
- Text that is extremely small, blurry or faint, handwriting, and numbers cut off by the edge of the picture.
- ID and phone numbers in forms that are not listed above.

It covers too much rather than too little. An order number of 14 to 18 digits can be taken for a card number, and a word that touches a number can be covered with it. So can the last word on the line above an email, if it has a dot or a dash in it. On a tilted picture the black areas are larger.

A tall phone screenshot takes about 10 to 20 seconds. For words in a PDF, use `document.pdf.redact`.
