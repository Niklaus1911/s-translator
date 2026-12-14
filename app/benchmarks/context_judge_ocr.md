# Judging two machine translations of comic chapters (from OCR), blind

You are judging English machine translations of Japanese, Korean and Chinese comic pages. Two versions, **X** and **Y**, were made by
the same model with different context settings. Which setting is X and which is Y changes from chapter to chapter
at random; don't try to guess it.

## The material

`app/out/ocr_ctx/judge/pairN.md` (N is given in your task; `benchmarks/context_ocr.py pair` writes it). Read
only that file. It holds 3 chapters ("episodes") of the free webcomic Pepper&Carrot, one each in Japanese, Korean
and Chinese, page by page. The source text was read from the page images by OCR, so it can hold misreadings.

- `REF (the whole page, official English)`: the official English edition's text of that page, top to bottom. It
  was written from the French original and doesn't line up balloon by balloon. Treat it as the truth about
  **meaning**: who does what, to whom, who "he/she/they" is. It is not a wording target.
- For each balloon, `SRC` is the OCR'd source text.
- `X=Y`: both versions gave the same English. Judge nothing here; use it only as context.
- `**DIFF**` with `X:` and `Y:`: the versions differ. **Judge these balloons.** "(none)" means that version gave
  the balloon no English at all; that is an error of category `meaning`.
- A misread SRC is not the versions' fault, but a version that gets the meaning REF shows despite it is better.

## What to flag

For every DIFF balloon, flag each version that has a real error a reader would notice. Wording that differs from
REF but means the same is not an error. Neither are style choices, shorter or longer lines, or
"Pond" vs "Lake".

Give each error one category:

- `who`: wrong person, number or gender. This covers a pronoun, a left-out Japanese subject or object filled in
  wrongly, the wrong speaker perspective (I/you/we), or the wrong addressee.
  - Example: REF "her powers", version "his powers" or "their powers" for one known woman.
  - Example: REF "I know this cave", version "You know this cave?".
- `term`: a name, title or term rendered wrongly, or differently from how the same version renders it elsewhere
  in the same chapter.
- `meaning`: any other meaning error, such as a wrong action, a lost negation or a garbled sense.
- `tone`: register or voice clearly wrong for the character, such as a rude line made polite or the reverse.
  Flag it only when it is clear.

For each error, also say `needs_earlier_pages`: `true` if getting it right needs information that is only on an
earlier page of the chapter (for example, who is being chased, or a character's gender established before).
Say `false` if the balloon's own page is enough.

## Per chapter

- `prefer`: "X", "Y" or "tie". Which version reads more like one coherent, consistent translation of the
  chapter, with a consistent voice, consistent terms, and the story followed?
- `why`: one short sentence.

## Output

Write the file `verdict_pairN.json` beside it with exactly this shape:

```json
{"errors": [{"id": "ep35_ja.p03.3", "wrong": "X", "category": "who", "needs_earlier_pages": true, "note": "..."}],
 "chapters": {"ep35_ja": {"prefer": "Y", "why": "..."}}}
```

- `id` is the backticked tag of the balloon.
- `wrong` is "X", "Y" or "both".
- `note` is at most about 15 words.

Go through every DIFF balloon of every chapter; don't sample. Don't edit or create any other file. When done,
reply with:

- the path of the file;
- the number of errors per version and category;
- the `prefer` counts.
