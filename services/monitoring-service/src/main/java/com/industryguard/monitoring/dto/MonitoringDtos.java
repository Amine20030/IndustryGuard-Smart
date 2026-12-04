package com.industryguard.monitoring.dto;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotEmpty;
import jakarta.validation.constraints.Size;
import java.util.List;
import java.util.UUID;

public final class MonitoringDtos {

    public record AnalyzeRequest(
            @NotBlank String machineCode,
            @NotEmpty @Size(min = 500, max = 500) List<Double> window,
            String model
    ) {}

    public record AiPredictRequest(
            List<Double> window,
            String model,
            Double threshold
    ) {}

    public record AiPredictResponse(
            String model_name,
            int predicted_class,
            String label,
            double score,
            double threshold,
            boolean alert_triggered,
            double latency_ms
    ) {}

    public record AnalyzeResponse(
            UUID recordId,
            String machineCode,
            String modelUsed,
            String label,
            double probability,
            double latencyMs,
            boolean degraded,
            boolean alertTriggered,
            UUID alertId
    ) {}
}
