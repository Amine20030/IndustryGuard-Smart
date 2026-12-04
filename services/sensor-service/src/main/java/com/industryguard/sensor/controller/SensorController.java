package com.industryguard.sensor.controller;

import com.industryguard.sensor.dto.SensorDtos;
import com.industryguard.sensor.entity.Machine;
import com.industryguard.sensor.entity.SensorWindow;
import com.industryguard.sensor.service.SensorService;
import jakarta.validation.Valid;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.*;

import java.util.List;

@RestController
@RequestMapping("/api/sensors")
public class SensorController {
    private final SensorService service;

    public SensorController(SensorService service) {
        this.service = service;
    }

    @PostMapping("/machines")
    @ResponseStatus(HttpStatus.CREATED)
    public Machine createMachine(@Valid @RequestBody SensorDtos.CreateMachineRequest req) {
        return service.createMachine(req);
    }

    @GetMapping("/machines")
    public List<Machine> listMachines() {
        return service.listMachines();
    }

    @PostMapping("/windows")
    @ResponseStatus(HttpStatus.CREATED)
    public SensorWindow ingestWindow(@Valid @RequestBody SensorDtos.IngestWindowRequest req) {
        return service.ingestWindow(req);
    }

    @GetMapping("/windows/{machineId}")
    public List<SensorWindow> recentWindows(@PathVariable Long machineId) {
        return service.recentWindows(machineId);
    }
}

