"""Evidence-driven evaluation and release-quality gates for Numen Script."""

from app.evaluation.alignment_metrics import AlignmentMetrics, calculate_alignment_metrics
from app.evaluation.comparison import ComparisonVerdict, compare_runs
from app.evaluation.diarization_metrics import DiarizationMetrics, calculate_diarization_metrics
from app.evaluation.manifest import (
    BenchmarkSample,
    CorpusManifest,
    CorpusSplit,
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
from app.evaluation.repair_metrics import (
    RepairEvaluationMetrics,
    RepairEvaluationSample,
    calculate_repair_evaluation_metrics,
)
from app.evaluation.runner import QualityLabRunner, QualityRunOptions
from app.evaluation.silence_metrics import SilenceMetrics, calculate_silence_metrics

__all__ = [
    "AlignmentMetrics",
    "BenchmarkSample",
    "BoundaryQualityMetrics",
    "BoundaryReferenceSegment",
    "ComparisonVerdict",
    "CorpusManifest",
    "CorpusSplit",
    "DiarizationMetrics",
    "ErrorRateMetrics",
    "PerformanceMetrics",
    "QualityLabRunner",
    "QualityRunOptions",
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
    "save_corpus_manifest",
]
