package com.industryguard.monitoring;

import com.industryguard.monitoring.client.AiInferenceClient;
import com.industryguard.monitoring.dto.MonitoringDtos;
import com.industryguard.monitoring.entity.Alert;
import com.industryguard.monitoring.entity.InferenceRecord;
import com.industryguard.monitoring.repository.AlertRepository;
import com.industryguard.monitoring.repository.InferenceRecordRepository;
import com.industryguard.monitoring.service.MonitoringService;
import io.github.resilience4j.circuitbreaker.CircuitBreaker;
import io.github.resilience4j.circuitbreaker.CircuitBreakerConfig;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

import java.time.Duration;
import java.util.Collections;
import java.util.function.Function;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
class MonitoringServiceTest {

    @Mock
    private InferenceRecordRepository recordRepository;
    @Mock
    private AlertRepository alertRepository;

    private static class StubAiClient extends AiInferenceClient {
        private final Function<MonitoringDtos.AiPredictRequest, MonitoringDtos.AiPredictResponse> handler;
        StubAiClient(Function<MonitoringDtos.AiPredictRequest, MonitoringDtos.AiPredictResponse> handler) {
            super("http://localhost:8000", 500);
            this.handler = handler;
        }
        @Override
        public MonitoringDtos.AiPredictResponse predict(MonitoringDtos.AiPredictRequest request) {
            return handler.apply(request);
        }
    }

    @BeforeEach
    void setUp() {
        lenient().when(recordRepository.save(any(InferenceRecord.class))).thenAnswer(inv -> inv.getArgument(0));
        lenient().when(alertRepository.save(any(Alert.class))).thenAnswer(inv -> inv.getArgument(0));
    }

    @Test
    void analyze_createsCriticalAlertOnAnomaly() {
        AiInferenceClient stub = new StubAiClient(req -> new MonitoringDtos.AiPredictResponse(
                "logreg_v3", 1, "ANOMALY", 0.94, 0.5, true, 1.4));
        MonitoringService service = new MonitoringService(stub, recordRepository, alertRepository, 0.5);

        var req = new MonitoringDtos.AnalyzeRequest("M-01", Collections.nCopies(500, 0.1), "logreg_v3");
        var resp = service.analyze(req);

        assertFalse(resp.degraded());
        assertTrue(resp.alertTriggered());
        assertEquals("ANOMALY", resp.label());
        verify(alertRepository).save(any(Alert.class));
    }

    @Test
    void analyze_handlesDegradedFallbackGracefully() {
        AiInferenceClient stub = new StubAiClient(req -> new MonitoringDtos.AiPredictResponse(
                "logreg_v3", -1, "DEGRADED_AI_UNAVAILABLE", 0.0, 0.5, false, 0.0));
        MonitoringService service = new MonitoringService(stub, recordRepository, alertRepository, 0.5);

        var req = new MonitoringDtos.AnalyzeRequest("M-01", Collections.nCopies(500, 0.1), "logreg_v3");
        var resp = service.analyze(req);

        assertTrue(resp.degraded());
        assertTrue(resp.alertTriggered());
        assertEquals("DEGRADED_AI_UNAVAILABLE", resp.label());
    }

    @Test
    void resilience4jCircuitBreaker_opensAfterFailuresAndCallsFallback() {
        CircuitBreakerConfig cfg = CircuitBreakerConfig.custom()
                .slidingWindowType(CircuitBreakerConfig.SlidingWindowType.COUNT_BASED)
                .slidingWindowSize(5)
                .minimumNumberOfCalls(3)
                .failureRateThreshold(50f)
                .waitDurationInOpenState(Duration.ofMillis(100))
                .permittedNumberOfCallsInHalfOpenState(1)
                .build();
        CircuitBreaker cb = CircuitBreaker.of("aiInferenceTest", cfg);
        AiInferenceClient client = new AiInferenceClient("http://localhost:8000", 500);
        var aiReq = new MonitoringDtos.AiPredictRequest(Collections.nCopies(500, 0.0), "logreg_v3", 0.5);

        assertEquals(CircuitBreaker.State.CLOSED, cb.getState());
        for (int i = 0; i < 3; i++) {
            MonitoringDtos.AiPredictResponse res;
            try {
                res = cb.executeSupplier(() -> { throw new RuntimeException("AI unreachable"); });
            } catch (Exception ex) {
                res = client.fallbackPredict(aiReq, ex);
            }
            assertEquals("DEGRADED_AI_UNAVAILABLE", res.label());
        }
        assertEquals(CircuitBreaker.State.OPEN, cb.getState());
    }
}
