# Numen annotation guide v1

This guide is normative for `annotation_policy_version = numen-annotation-v1`.
Changing any rule requires a new guide digest and corpus revision.

## Workflow and provenance

1. Materialize and hash the original audio before annotation.
2. Annotate blind to the candidate output. A model transcript may be used only as
   an aid and must be recorded as `automated_transcript_used: true`.
3. A second human reviews text, timings, speakers, silence, boundaries, and
   challenge labels. Annotator and reviewer IDs must differ.
4. Hard/extreme double annotations preserve the secondary annotator ID and an
   agreement score. Every flagged disagreement is adjudicated before test freeze.
5. Freeze stable entity IDs and all bytes. Corrections create a new reference
   revision and corpus root; frozen files are never overwritten in place.

## Verbatim text

- Transcribe intelligible spoken content, including fillers, repetitions, false
  starts, and self-corrections. Do not “improve” grammar or remove disfluencies.
- Mark unintelligible speech using the project token defined in the reference
  metadata; never guess a word to avoid a deletion.
- Preserve spoken language per span. Do not translate code-switch content.
- Normalize whitespace only. Unicode is NFC. Case and punctuation remain in the
  display reference even though primary WER uses the scoring policy.

## Fillers, numbers, entities, punctuation, and capitalization

- Fillers (`uh`, `um`, `э`, `ну`, language equivalents) are lexical tokens when
  audible.
- Write numbers as heard in the verbatim display reference; the machine scoring
  policy defines the comparison form. Keep dates, decimals, currencies, units,
  phone fragments, and identifiers as separately reviewable challenge spans.
- Preserve names and domain terms without phonetic invention. Add an entity
  challenge label when spelling is verified.
- Punctuation and capitalization reflect audible syntax and the house style; they
  are scored diagnostically, not silently folded into primary WER.

## Segments, words, and boundaries

- Segment start/end enclose audible speech, not padding. Word spans are finite,
  positive, monotonic inside their segment, non-overlapping within one speaker
  stream, and contained by the parent segment.
- Cross-speaker overlap is represented by overlapping speaker segments. Never
  serialize overlapping speakers into one anonymous turn merely to satisfy a
  monotonicity check.
- Boundary events cover chunk-risk positions, clipped first/last words, very short
  turns, and reconciliation-sensitive transitions. Short backchannels remain
  independent utterances.
- Zero-duration, reversed, outside-audio, and outside-parent spans are invalid.

## Speakers and meetings

- Use stable anonymous speaker labels within a recording and stable
  `speaker_group_ids` across recordings where permitted by the governance record.
- Every multi-speaker speech segment has one speaker. Simultaneous speech uses
  separate overlapping segments. Do not infer real identity, gender, or ethnicity.
- Speaker/session/source groups must not cross dataset splits.

## Silence and challenge labels

- Silence regions contain no intelligible speech. Keep music-only/noise-only
  regions distinguishable through their label/metadata.
- Challenge kinds are controlled identifiers: `accented_english`,
  `code_switch_ru_uk`, `code_switch_uk_en`, `code_switch_ru_en`,
  `code_switch_es_en`, `code_switch_pl_en`, `overlapping_speech`,
  `short_backchannel`, `noise`, `reverb`, `music`, and `silence`.
- Challenge intervals may overlap because one span can be both noisy and
  code-switched. Each has a stable ID and reviewer-confirmed extent.

## Component review record

Reference provenance lists `reviewed_components` from: `text`, `segments`,
`words`, `speakers`, `silence`, `boundaries`, and `challenges`. PCQ release expects
all policy-required components, annotation state `frozen` for test, matching guide
and normalization digests, and distinct human reviewer provenance.
