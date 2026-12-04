package com.industryguard.monitoring.service;

import com.industryguard.monitoring.client.AiInferenceClient;
import com.industryguard.monitoring.dto.MonitoringDtos;
import com.industryguard.monitoring.entity.Alert;
import com.industryguard.monitoring.entity.InferenceRecord;
import com.industryguard.monitoring.repository.AlertRepository;
import com.industryguard.monitoring.repository.InferenceRecordRepository;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.List;
import java.util.NoSuchElementException;
import java.util.UUID;

@Service
public class MonitoringService {

    private final AiInferenceClient aiClient;
    private final InferenceRecordRepository recordRepository;
    private final AlertRepository alertRepository;
    private final double alertThreshold;

    public MonitoringService(
            AiInferenceClient aiClient,
            InferenceRecordRepository recordRepository,
            AlertRepository alertRepository,
            @Value("${ai.alert-threshold:0.5}") double alertThreshold) {
        this.aiClient = aiClient;
        this.recordRepository = recordRepository;
        this.alertRepository = alertRepository;
        this.alertThreshold = alertThreshold;
    }

    @Transactional
    public MonitoringDtos.AnalyzeResponse analyze(MonitoringDtos.AnalyzeRequest req) {
        String modelName = (req.model() == null || req.model().isBlank()) ? "logreg_v3" : req.model();
        var aiReq = new MonitoringDtos.AiPredictRequest(req.window(), modelName, alertThreshold);
        MonitoringDtos.AiPredictResponse aiResp = aiClient.predict(aiReq);

        boolean degraded = "DEGRADED_AI_UNAVAILABLE".equals(aiResp.label());

        InferenceRecord record = recordRepository.save(new InferenceRecord(
                req.machineCode(),
                aiResp.model_name(),
                aiResp.label(),
                aiResp.score(),
                aiResp.latency_ms(),
                degraded
        ));

        UUID alertId = null;
        boolean alertTriggered = false;

        if (degraded) {
            Alert alert = alertRepository.save(new Alert(
                    req.machineCode(),
                    "WARNING",
                    "Service IA indisponible — mode dégradé activé (Circuit Breaker)",
                    0.0
            ));
            alertId = alert.getId();
            alertTriggered = true;
        } else if (aiResp.alert_triggered() || "ANOMALY".equalsIgnoreCase(aiResp.label()) || aiResp.score() >= alertThreshold) {
            Alert alert = alertRepository.save(new Alert(
                    req.machineCode(),
                    "CRITICAL",
                    String.format("Anomalie détectée par %s (score=%.3f)", aiResp.model_name(), aiResp.score()),
                    aiResp.score()
            ));
            alertId = alert.getId();
            alertTriggered = true;
        }

        return new MonitoringDtos.AnalyzeResponse(
                record.getId(),
                record.getMachineCode(),
                record.getModelUsed(),
                record.getLabel(),
                record.getProbability(),
                record.getLatencyMs(),
                degraded,
                alertTriggered,
                alertId
        );
    }

    public List<Alert> listAlerts(boolean activeOnly) {
        return activeOnly
                ? alertRepository.findByAcknowledgedFalseOrderByCreatedAtDesc()
                : alertRepository.findTop50ByOrderByCreatedAtDesc();
    }

    @Transactional
    public Alert acknowledgeAlert(UUID id) {
        Alert alert = alertRepository.findById(id)
                .orElseThrow(() -> new NoSuchElementException("Alerte introuvable : " + id));
        alert.acknowledge();
        return alertRepository.save(alert);
    }

    public List<InferenceRecord> history() {
        return recordRepository.findTop50ByOrderByCreatedAtDesc();
    }
}
