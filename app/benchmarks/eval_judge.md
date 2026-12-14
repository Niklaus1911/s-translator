# Judging two machine translations, blind

You are judging English machine translations of comics and dialogues written in Japanese, Korean or Chinese. Two
versions, **X** and **Y**, were made by machine translation with different settings. Which setting is X and which
is Y changes from chapter to chapter at random; don't try to guess it.

## The material

`app/out/eval/judge/pairN.md` (N is given in your task; `benchmarks/eval_bench.py pair` writes it). Read only that
file. It holds chapters from several sets, page by page, line by line, in reading order. A chapter's heading says
its set and source language:

- `pc_ja`, `pc_kr`, `pc_cn`: the free webcomic Pepper&Carrot in Japanese, Korean or Chinese. Its English edition
  was translated from the French original, so its wording is free.
- `mantra_ja`, `mantra_zh`: published Japanese manga (and their professional Chinese translation), with a
  professional English translation.
- `bsd_ja`: business conversations written in Japanese, five lines a page, without speaker names; consecutive
  lines are usually different speakers.

For each line:

- `SRC`: the source text.
- `REF`: a professional English translation of the same line. Treat it as the truth about **meaning**: who does
  what, to whom, who "he/she/they" is, what is asked or refused. It is not a wording target.
- `X=Y`: both versions gave the same English. Judge nothing here; use it only as context.
- `**DIFF**` with `X:` and `Y:`: the versions differ. **Judge these lines.**

## What to flag

For every DIFF line, flag each version that has a real error a reader would notice. Wording that differs from REF
but means the same is not an error. Neither are style choices, shorter or longer lines, or near-synonyms.

Give each error one category:

- `who`: wrong person, number or gender. This covers a pronoun, a left-out subject or object filled in wrongly,
  the wrong speaker perspective (I/you/we), or the wrong addressee.
  - Example: REF "her powers", version "his powers" or "their powers" for one known woman.
  - Example: REF "I know this cave", version "You know this cave?".
- `term`: a name, title or term rendered wrongly, or differently from how the same version renders it elsewhere
  in the same chapter.
- `meaning`: any other meaning error, such as a wrong action, a lost negation, a garbled sense, a line left
  untranslated or empty, or source characters left in the English.
- `tone`: register or voice clearly wrong, such as a rude line made polite or the reverse, or a business
  conversation made casual. Flag it only when it is clear.

For each error, also say `needs_earlier_pages`: `true` if getting it right needs information that is only on an
earlier page of the chapter; `false` if the line's own page is enough.

## Per chapter

- `prefer`: "X", "Y" or "tie". Which version reads more like one coherent, consistent translation of the
  chapter, with a consistent voice, consistent terms, and the story or conversation followed?
- `why`: one short sentence.

## Output

Write the file `verdict_pairN.json` beside it with exactly this shape:

```json
{"errors": [{"id": "pc_kr/ep12_Autumn-Clearout/ep12p03.3", "wrong": "X", "category": "who",
             "needs_earlier_pages": true, "note": "..."}],
 "chapters": {"pc_kr/ep12_Autumn-Clearout": {"prefer": "Y", "why": "..."}}}
```

- `id` is the backticked tag of the line.
- `wrong` is "X", "Y" or "both".
- `note` is at most about 15 words.
- The `chapters` keys are the chapter headings' tags (set/chapter), without the language.

Go through every DIFF line of every chapter; don't sample. Don't edit or create any other file. When done, reply
with:

- the path of the file;
- the number of errors per version and category;
- the `prefer` counts.
