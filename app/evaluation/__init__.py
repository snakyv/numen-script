"""Evidence-driven evaluation and release-quality gates for Numen Script."""

from app.evaluation.alignment_metrics import AlignmentMetrics, calculate_alignment_metrics
from app.evaluation.comparison import ComparisonVerdict, compare_runs
from app.evaluation.diarization_metrics import DiarizationMetrics, calculate_diarization_metrics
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
    load_qualification_policy,
    qualify_corpus,
)
from app.evaluation.reference_schema import REFERENCE_SCHEMA_VERSION
from app.evaluation.repair_metrics import (
    RepairEvaluationMetrics,
    RepairEvaluationSample,
    calculate_repair_evaluation_metrics,
)
from app.evaluation.runner import QualityLabRunner, QualityRunOptions
from app.evaluation.silence_metrics import SilenceMetrics, calculate_silence_metrics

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
    "DiarizationMetrics",
    "ErrorRateMetrics",
    "MetricAvailabilityStatus",
    "MetricEnvelope",
    "PerformanceMetrics",
    "QualificationPolicy",
    "QualificationPolicyError",
    "QualityLabRunner",
    "QualityRunOptions",
    "REFERENCE_SCHEMA_VERSION",
    "RepairEvaluationMetrics",
    "RepairEvaluationSample",
    "SampleDifficulty",
    "SilenceMetrics",
    "calculate_alignment_metrics",
    "calculate_boundary_quality_metrics",
    "calculate_cer",
    "calculate_diarization_metrics",
    "calculate_error_rates",
    "calculate_performance_metrics",
    "calculate_repair_evaluation_metrics",
    "calculate_rtf",
    "calculate_silence_metrics",
    "calculate_wer",
    "compare_runs",
    "load_corpus_manifest",
    "load_qualification_policy",
    "qualify_corpus",
    "save_corpus_manifest",
]
