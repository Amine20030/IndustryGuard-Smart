package com.industryguard.monitoring.entity;

import jakarta.persistence.*;
import java.time.Instant;
import java.util.UUID;

@Entity
@Table(name = "alerts")
public class Alert {

    @Id
    @GeneratedValue(strategy = GenerationType.UUID)
    private UUID id;

    @Column(nullable = false, length = 64)
    private String machineCode;

    @Column(nullable = false, length = 32)
    private String severity; // CRITICAL, WARNING

    @Column(nullable = false, length = 256)
    private String message;

    @Column(nullable = false)
    private double probability;

    @Column(nullable = false)
    private boolean acknowledged = false;

    @Column(nullable = false)
    private Instant createdAt = Instant.now();

    private Instant acknowledgedAt;

    protected Alert() {}

    public Alert(String machineCode, String severity, String message, double probability) {
        this.machineCode = machineCode;
        this.severity = severity;
        this.message = message;
        this.probability = probability;
        this.createdAt = Instant.now();
    }

    public void acknowledge() {
        this.acknowledged = true;
        this.acknowledgedAt = Instant.now();
    }

    public UUID getId() { return id; }
    public String getMachineCode() { return machineCode; }
    public String getSeverity() { return severity; }
    public String getMessage() { return message; }
    public double getProbability() { return probability; }
    public boolean isAcknowledged() { return acknowledged; }
    public Instant getCreatedAt() { return createdAt; }
    public Instant getAcknowledgedAt() { return acknowledgedAt; }
}

