# Supplementary

The supplementary data extends DiscoPhon with resources that are not part of the benchmark, and may not be
available for every language. Unlike the benchmark assets, the supplementary data is not pinned: resources and
languages may be added or updated over time.

## Download

```bash
python -m discophon.prepare download $DATA --supplementary
```

This downloads the benchmark assets if they are not there yet, then all the supplementary data to
`$DATA/supplementary`, with one directory per resource, replacing any previous version. The audio of the `train-100h`
split of English, French, and German is added to `$DATA/audio/{code}/all`, unless it is already there. If you need
the Common Voice audio of the `train-100h` split, run it before
[preparing Common Voice](../guide/prepare.md#download-and-process-common-voice-data): the clips listed in the
supplementary manifests are then converted along with the others, in `$DATA/audio/{code}/all`. If Common Voice is
already prepared, run the `commonvoice` command again: it converts only the clips that are not there yet.

You can also download the archives manually:

- Manifests, speakers, and word alignments:
  [discophon_supplementary.tar.gz](https://cognitive-ml.fr/downloads/phoneme-discovery/discophon_supplementary.tar.gz).
  Extract it in `$DATA`:
  `tar xzf discophon_supplementary.tar.gz -C $DATA`.
- Audio of the 100h training sets of
  [English](https://cognitive-ml.fr/downloads/phoneme-discovery/discophon_supplementary_audio_eng.tar),
  [French](https://cognitive-ml.fr/downloads/phoneme-discovery/discophon_supplementary_audio_fra.tar), and
  [German](https://cognitive-ml.fr/downloads/phoneme-discovery/discophon_supplementary_audio_deu.tar)
  (about 10 GB each). Extract them in `$DATA`:
  `tar xf discophon_supplementary_audio_eng.tar --strip-components=1 -C $DATA`.

Each archive has its SHA256 next to it, at the same address followed by `.sha256`.

```
$DATA/supplementary
├── train-100h
│   ├── LICENSES.md
│   ├── attribution-fra.tsv
│   ├── manifest-{code}-train-100h.csv
│   └── speakers.jsonl
└── word-alignment
    └── words-{code}-{split}.txt
$DATA/audio/{eng,fra,deu}/all
└── {fileid}.wav                     # audio of the train-100h split
```

## 100h training sets

`train-100h` contains training sets of about 100 hours, ten times the size of `train-10h`:

| Language         | Code  | Duration | Utterances | Speakers |
|------------------|-------|---------:|-----------:|---------:|
| German           | `deu` |     100h |     23,796 |       29 |
| Swahili          | `swa` |     100h |     65,591 |    1,103 |
| Tamil            | `tam` |     100h |     60,305 |      609 |
| Thai             | `tha` |     100h |     82,247 |    6,057 |
| Turkish          | `tur` |     100h |     89,512 |    1,645 |
| Ukrainian        | `ukr` |      85h |     66,886 |    1,111 |
| Basque           | `eus` |     100h |     61,538 |    8,166 |
| English          | `eng` |     100h |     23,866 |      100 |
| French           | `fra` |     100h |     22,975 |       50 |
| Mandarin Chinese | `cmn` |     100h |     67,319 |    4,418 |
| Japanese         | `jpn` |     100h |     77,715 |    6,225 |

Common Voice 27.0 does not have 100 hours of Ukrainian that meet the constraints below. There is no 100h training set
for Wolof.

Each manifest has the same format as the other ones, and extends the `train-10h` manifest of its language: it starts
with the `train-10h` files, followed by about 90 hours of other read speech. For the Common Voice languages, these are
validated clips of Common Voice 27.0, added in a random order under these constraints:

- no speaker of the dev or test sets,
- no sentence of the dev or test sets (same identifier, same text, or same text up to punctuation and spaces),
- clips between 2 and 20 seconds,
- at most 3 recordings of the same sentence, preferring sentences not recorded yet,
- at most 1 hour per speaker for Basque, Swahili, Mandarin Chinese, and Japanese, at most 5 hours for Thai and Tamil,
  and no limit for Turkish and Ukrainian.

For English and German, they are files of the train set of [Multilingual LibriSpeech](https://www.openslr.org/94/)
(MLS, 10 to 20 seconds each), and for French, segments of audiobooks of [audiocite.net](https://www.openslr.org/139/)
with a CC BY-SA license, cut with the same voice activity detection as `train-10h` (0.5 to 30 seconds). They have no
speaker or book in common with the dev and test sets, and no reader of `train-10h` under another identifier. English
has 50 hours per gender and 1 hour per added speaker. German has few readers left in MLS: the gender is not balanced
(39 hours of women, 61 of men), and the two largest readers have 31 hours each. French has 50 hours per gender, and
at most 4.2 hours per added speaker.

`speakers.jsonl` gives the gender of the speakers of these manifests, in the same format as
`$DATA/manifest/speakers.jsonl`.

The added files keep the license of their source: CC0 for Common Voice, CC BY 4.0 for MLS, and CC BY-SA and Licence
Art Libre for the French readings. `LICENSES.md` gives the sources, licenses, and changes made.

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
