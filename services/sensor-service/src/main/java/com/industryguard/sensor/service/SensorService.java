package com.industryguard.sensor.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.industryguard.sensor.dto.SensorDtos;
import com.industryguard.sensor.entity.Machine;
import com.industryguard.sensor.entity.SensorWindow;
import com.industryguard.sensor.repository.MachineRepository;
import com.industryguard.sensor.repository.SensorWindowRepository;
import org.springframework.stereotype.Service;

import java.util.List;

@Service
public class SensorService {
    private final MachineRepository machineRepo;
    private final SensorWindowRepository windowRepo;
    private final ObjectMapper objectMapper;

    public SensorService(MachineRepository machineRepo, SensorWindowRepository windowRepo, ObjectMapper objectMapper) {
        this.machineRepo = machineRepo;
        this.windowRepo = windowRepo;
        this.objectMapper = objectMapper;
    }

    public Machine createMachine(SensorDtos.CreateMachineRequest req) {
        return machineRepo.findByCode(req.code())
                .orElseGet(() -> machineRepo.save(new Machine(req.code(), req.name(), req.location())));
    }

    public List<Machine> listMachines() {
        return machineRepo.findAll();
    }

    public SensorWindow ingestWindow(SensorDtos.IngestWindowRequest req) {
        try {
            SensorWindow w = new SensorWindow();
            w.setMachineId(req.machineId());
            w.setSensorType(req.sensorType());
            w.setSampleLength(req.values().size());
            w.setPayloadJson(objectMapper.writeValueAsString(req.values()));
            return windowRepo.save(w);
        } catch (Exception e) {
            throw new IllegalStateException("Erreur de sérialisation de la fenêtre capteur", e);
        }
    }

    public List<SensorWindow> recentWindows(Long machineId) {
        return windowRepo.findTop20ByMachineIdOrderByCapturedAtDesc(machineId);
    }
}

