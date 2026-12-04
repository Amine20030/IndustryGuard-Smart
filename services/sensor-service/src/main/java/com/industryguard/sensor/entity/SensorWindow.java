package com.industryguard.sensor.entity;

import jakarta.persistence.*;
import java.time.Instant;

@Entity
@Table(name = "sensor_windows")
public class SensorWindow {
    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(nullable = false)
    private Long machineId;

    @Column(nullable = false)
    private String sensorType;

    @Column(nullable = false)
    private int sampleLength;

    @Column(columnDefinition = "TEXT", nullable = false)
    private String payloadJson;

    @Column(nullable = false)
    private Instant capturedAt = Instant.now();

    public SensorWindow() {}

    public Long getId() { return id; }
    public void setId(Long id) { this.id = id; }
    public Long getMachineId() { return machineId; }
    public void setMachineId(Long machineId) { this.machineId = machineId; }
    public String getSensorType() { return sensorType; }
    public void setSensorType(String sensorType) { this.sensorType = sensorType; }
    public int getSampleLength() { return sampleLength; }
    public void setSampleLength(int sampleLength) { this.sampleLength = sampleLength; }
    public String getPayloadJson() { return payloadJson; }
    public void setPayloadJson(String payloadJson) { this.payloadJson = payloadJson; }
    public Instant getCapturedAt() { return capturedAt; }
    public void setCapturedAt(Instant capturedAt) { this.capturedAt = capturedAt; }
}

