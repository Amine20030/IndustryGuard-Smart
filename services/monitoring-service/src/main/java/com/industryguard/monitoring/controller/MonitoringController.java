package com.industryguard.monitoring.controller;

import com.industryguard.monitoring.dto.MonitoringDtos;
import com.industryguard.monitoring.entity.Alert;
import com.industryguard.monitoring.entity.InferenceRecord;
import com.industryguard.monitoring.service.MonitoringService;
import jakarta.validation.Valid;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.*;

import java.util.List;
import java.util.NoSuchElementException;
import java.util.UUID;

@RestController
@RequestMapping("/api/monitoring")
public class MonitoringController {

    private final MonitoringService monitoringService;

    public MonitoringController(MonitoringService monitoringService) {
        this.monitoringService = monitoringService;
    }

    @PostMapping("/analyze")
    public MonitoringDtos.AnalyzeResponse analyze(@Valid @RequestBody MonitoringDtos.AnalyzeRequest req) {
        return monitoringService.analyze(req);
    }

    @GetMapping("/alerts")
    public List<Alert> listAlerts(@RequestParam(defaultValue = "false") boolean activeOnly) {
        return monitoringService.listAlerts(activeOnly);
    }

    @PatchMapping("/alerts/{id}/ack")
    public Alert acknowledgeAlert(@PathVariable UUID id) {
        return monitoringService.acknowledgeAlert(id);
    }

    @GetMapping("/history")
    public List<InferenceRecord> history() {
        return monitoringService.history();
    }

    @ExceptionHandler(NoSuchElementException.class)
    @ResponseStatus(HttpStatus.NOT_FOUND)
    public java.util.Map<String, String> handleNotFound(NoSuchElementException ex) {
        return java.util.Map.of("error", ex.getMessage());
    }
}

