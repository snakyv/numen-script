"""Evidence-driven evaluation and release-quality gates for Numen Script."""

from app.evaluation.alignment_metrics import AlignmentMetrics, calculate_alignment_metrics
from app.evaluation.challenge_metrics import (
    IntervalDetectionMetrics,
    SubtitleDiagnostics,
    TokenCategoryMetrics,
    calculate_interval_detection_metrics,
    calculate_subtitle_diagnostics,
)
from app.evaluation.comparison import ComparisonVerdict, compare_runs
from app.evaluation.cpu_fast_path_gate import (
    CpuFastPathGatePair,
    CpuFastPathGateReport,
    evaluate_cpu_fast_path_gate,
)
from app.evaluation.diarization_metrics import DiarizationMetrics, calculate_diarization_metrics
from app.evaluation.hallucination_metrics import (
    TimedReferenceHallucinationMetrics,
    calculate_timed_reference_hallucination_metrics,
)
from app.evaluation.manifest import (
    CORPUS_SCHEMA_VERSION,
    AnnotationRecord,
    AnnotationState,
    BenchmarkSample,
    CorpusManifest,
    CorpusSplit,
    CorpusState,
    SampleDifficulty,
    load_corpus_manifest,
    save_corpus_manifest,
)
from app.evaluation.meeting_metrics import (
    MeetingWordMetrics,
    StandardDiarizationMetrics,
    calculate_meeting_word_metrics,
    calculate_standard_diarization_metrics,
)
from app.evaluation.metrics import (
    BoundaryQualityMetrics,
    BoundaryReferenceSegment,
    ErrorRateMetrics,
    PerformanceMetrics,
    calculate_boundary_quality_metrics,
    calculate_cer,
    calculate_error_rates,
    calculate_performance_metrics,
    calculate_rtf,
    calculate_wer,
)
from app.evaluation.qualification import (
    CorpusQualificationReport,
    MetricAvailabilityStatus,
    MetricEnvelope,
    QualificationPolicy,
    QualificationPolicyError,
    StratumCoverage,
    load_qualification_policy,
    qualify_corpus,
)
from app.evaluation.reference_schema import REFERENCE_SCHEMA_VERSION
from app.evaluation.reference_trust import (
    ReferenceEvidenceTrust,
    classify_reference_evidence,
)
from app.evaluation.repair_metrics import (
    RepairEvaluationMetrics,
    RepairEvaluationSample,
    calculate_repair_evaluation_metrics,
)
from app.evaluation.runner import QualityLabRunner, QualityRunOptions
from app.evaluation.silence_metrics import SilenceMetrics, calculate_silence_metrics
from app.evaluation.statistics import (
    PairedMetricComparison,
    PairedObservation,
    PairedVerdict,
    paired_block_bootstrap,
)
from app.evaluation.timing_invariants import (
    TimingInvariantIssue,
    TimingInvariantSummary,
    validate_nested_words,
    validate_timing_sequence,
)

__all__ = [
    "AlignmentMetrics",
    "AnnotationRecord",
    "AnnotationState",
    "BenchmarkSample",
    "BoundaryQualityMetrics",
    "BoundaryReferenceSegment",
    "CORPUS_SCHEMA_VERSION",
    "ComparisonVerdict",
    "CorpusManifest",
    "CorpusQualificationReport",
    "CorpusSplit",
    "CorpusState",
    "CpuFastPathGatePair",
    "CpuFastPathGateReport",
    "DiarizationMetrics",
    "ErrorRateMetrics",
    "IntervalDetectionMetrics",
    "MeetingWordMetrics",
    "MetricAvailabilityStatus",
    "MetricEnvelope",
    "PerformanceMetrics",
    "PairedMetricComparison",
    "PairedObservation",
    "PairedVerdict",
    "QualificationPolicy",
    "QualificationPolicyError",
    "QualityLabRunner",
    "QualityRunOptions",
    "REFERENCE_SCHEMA_VERSION",
    "ReferenceEvidenceTrust",
    "RepairEvaluationMetrics",
    "RepairEvaluationSample",
    "SampleDifficulty",
    "SilenceMetrics",
    "StandardDiarizationMetrics",
    "StratumCoverage",
    "SubtitleDiagnostics",
    "TimingInvariantIssue",
    "TimingInvariantSummary",
    "TimedReferenceHallucinationMetrics",
    "TokenCategoryMetrics",
    "calculate_alignment_metrics",
    "calculate_boundary_quality_metrics",
    "calculate_cer",
    "calculate_diarization_metrics",
    "calculate_error_rates",
    "calculate_interval_detection_metrics",
    "calculate_timed_reference_hallucination_metrics",
    "classify_reference_evidence",
    "calculate_meeting_word_metrics",
    "calculate_performance_metrics",
    "calculate_repair_evaluation_metrics",
    "calculate_rtf",
    "calculate_silence_metrics",
    "calculate_standard_diarization_metrics",
    "calculate_subtitle_diagnostics",
    "calculate_wer",
    "compare_runs",
    "evaluate_cpu_fast_path_gate",
    "load_corpus_manifest",
    "load_qualification_policy",
    "qualify_corpus",
    "paired_block_bootstrap",
    "save_corpus_manifest",
    "validate_nested_words",
    "validate_timing_sequence",
]
