package com.industryguard.monitoring.client;

import com.industryguard.monitoring.dto.MonitoringDtos;
import io.github.resilience4j.circuitbreaker.annotation.CircuitBreaker;
import io.github.resilience4j.retry.annotation.Retry;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;

/**
 * Client HTTP synchrone vers ai-inference-service (FastAPI) protégé par Resilience4j
 * (Retry + CircuitBreaker + Timeout + Fallback DEGRADED_AI_UNAVAILABLE).
 */
@Component
public class AiInferenceClient {

    private static final Logger log = LoggerFactory.getLogger(AiInferenceClient.class);
    private final RestClient restClient;

    public AiInferenceClient(
            @Value("${ai.service.url:http://ai-inference-service:8000}") String baseUrl,
            @Value("${ai.service.timeout-ms:2000}") int timeoutMs) {
        SimpleClientHttpRequestFactory factory = new SimpleClientHttpRequestFactory();
        factory.setConnectTimeout(timeoutMs);
        factory.setReadTimeout(timeoutMs);
        this.restClient = RestClient.builder()
                .baseUrl(baseUrl)
                .requestFactory(factory)
                .build();
    }

    @Retry(name = "aiInference")
    @CircuitBreaker(name = "aiInference", fallbackMethod = "fallbackPredict")
    public MonitoringDtos.AiPredictResponse predict(MonitoringDtos.AiPredictRequest request) {
        return restClient.post()
                .uri("/predict")
                .contentType(MediaType.APPLICATION_JSON)
                .body(request)
                .retrieve()
                .body(MonitoringDtos.AiPredictResponse.class);
    }

    @SuppressWarnings("unused")
    public MonitoringDtos.AiPredictResponse fallbackPredict(
            MonitoringDtos.AiPredictRequest request, Throwable cause) {
        log.warn("Fallback Resilience4j activé ({}): {}",
                cause.getClass().getSimpleName(), cause.getMessage());
        return new MonitoringDtos.AiPredictResponse(
                request.model() != null ? request.model() : "logreg_v3",
                -1,
                "DEGRADED_AI_UNAVAILABLE",
                0.0,
                request.threshold() != null ? request.threshold() : 0.5,
                false,
                0.0
        );
    }
}
