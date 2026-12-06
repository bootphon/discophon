# Supplementary

The supplementary data extends DiscoPhon with resources that are not part of the benchmark, and may not be
available for every language. Unlike the benchmark assets, the supplementary data is not pinned: resources and
languages may be added or updated over time.

## Download

```bash
python -m discophon.prepare supplementary $DATA
```

This downloads all the supplementary data to `$DATA/supplementary`, with one directory per resource, and replaces any
previous version. If you need the Common Voice audio of the `train-100h` split, run it before
[preparing Common Voice](../guide/prepare.md#download-and-process-common-voice-data): the clips listed in the
supplementary manifests are then converted along with the others, in `$DATA/audio/{code}/all`. If Common Voice is
already prepared, run the `commonvoice` command again: it converts only the clips that are not there yet.

```
$DATA/supplementary
├── train-100h
│   ├── manifest-{code}-train-100h.csv
│   └── speakers.jsonl
└── word-alignment
    └── words-{code}-{split}.txt
```

## 100h training sets

`train-100h` contains training sets of about 100 hours, ten times the size of `train-10h`, for the Common Voice
languages:

| Language         | Code  | Duration | Utterances | Speakers |
|------------------|-------|---------:|-----------:|---------:|
| Swahili          | `swa` |     100h |     65,591 |    1,103 |
| Tamil            | `tam` |     100h |     60,305 |      609 |
| Thai             | `tha` |     100h |     82,247 |    6,057 |
| Turkish          | `tur` |     100h |     89,512 |    1,645 |
| Ukrainian        | `ukr` |      85h |     66,886 |    1,111 |
| Basque           | `eus` |     100h |     61,538 |    8,166 |
| Mandarin Chinese | `cmn` |     100h |     67,319 |    4,418 |
| Japanese         | `jpn` |     100h |     77,715 |    6,225 |

Common Voice 27.0 does not have 100 hours of Ukrainian that meet the constraints below.
English, French, and German will be added later. There is no 100h training set for Wolof.

Each manifest has the same format as the other ones, and extends the `train-10h` manifest of its language: it starts
with the `train-10h` files, followed by validated clips of Common Voice 27.0, added in a random order under these
constraints:

- no speaker of the dev or test sets,
- no sentence of the dev or test sets (same identifier, same text, or same text up to punctuation and spaces),
- clips between 2 and 20 seconds,
- at most 3 recordings of the same sentence, preferring sentences not recorded yet,
- at most 1 hour per speaker for Basque, Swahili, Mandarin Chinese, and Japanese, at most 5 hours for Thai and Tamil,
  and no limit for Turkish and Ukrainian.

`speakers.jsonl` gives the gender of the speakers of these manifests, in the same format as
`$DATA/manifest/speakers.jsonl`.

To finetune a model on these sets, give the path to the manifest wherever a training manifest is expected, for example
to [finetune the baselines](../guide/baselines.md).

## Word alignments

`word-alignment` contains word-level alignments of the dev and test sets of every language. They cover every file of
these sets, and use the same format as the phone alignments in `$DATA/alignment`, with words instead of phones:

```
#file onset offset #word
F07_O_001 0.000000 0.180000 nach
F07_O_001 0.180000 0.570000 verlauf
```

Times are in seconds. Unlike the phone alignments, silences are not listed: there are gaps between words, and before
the first word of a file. The transcription follows each corpus (e.g. the English words are uppercase).

For the Common Voice languages, the word alignments come from the same VoxCommunis TextGrids as the phone alignments, so
their boundaries are on the 10 ms frames of the phone alignments. The words are those of the aligned transcripts.
Languages written without spaces are already split: Japanese in chunks with their particles (`木村 / さんは / 写真を / 見せて`),
Thai and Mandarin Chinese in dictionary words (`เขา / มี / เครื่องดนตรี`, `历史学家 / 称 / 他们 / 为`). A word boundary can fall
inside a segment of the phone alignment, when the same phone ends a word and starts the next one.
