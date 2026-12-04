package com.industryguard.monitoring.entity;

import jakarta.persistence.*;
import java.time.Instant;
import java.util.UUID;

@Entity
@Table(name = "inference_records")
public class InferenceRecord {

    @Id
    @GeneratedValue(strategy = GenerationType.UUID)
    private UUID id;

    @Column(nullable = false, length = 64)
    private String machineCode;

    @Column(nullable = false, length = 64)
    private String modelUsed;

    @Column(nullable = false, length = 32)
    private String label;

    @Column(nullable = false)
    private double probability;

    @Column(nullable = false)
    private double latencyMs;

    @Column(nullable = false)
    private boolean degraded;

    @Column(nullable = false)
    private Instant createdAt = Instant.now();

    protected InferenceRecord() {}

    public InferenceRecord(String machineCode, String modelUsed, String label,
                           double probability, double latencyMs, boolean degraded) {
        this.machineCode = machineCode;
        this.modelUsed = modelUsed;
        this.label = label;
        this.probability = probability;
        this.latencyMs = latencyMs;
        this.degraded = degraded;
        this.createdAt = Instant.now();
    }

    public UUID getId() { return id; }
    public String getMachineCode() { return machineCode; }
    public String getModelUsed() { return modelUsed; }
    public String getLabel() { return label; }
    public double getProbability() { return probability; }
    public double getLatencyMs() { return latencyMs; }
    public boolean isDegraded() { return degraded; }
    public Instant getCreatedAt() { return createdAt; }
}

