package com.industryguard.sensor.dto;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Size;
import java.util.List;

public class SensorDtos {
    public record CreateMachineRequest(
            @NotBlank String code,
            @NotBlank String name,
            String location
    ) {}

    public record IngestWindowRequest(
            @NotNull Long machineId,
            @NotBlank String sensorType,
            @NotNull @Size(min = 500, max = 500, message = "La fenêtre doit contenir exactement 500 échantillons")
            List<Double> values
    ) {}
}

