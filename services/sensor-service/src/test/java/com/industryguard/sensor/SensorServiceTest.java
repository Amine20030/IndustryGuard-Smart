package com.industryguard.sensor;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.industryguard.sensor.dto.SensorDtos;
import com.industryguard.sensor.entity.Machine;
import com.industryguard.sensor.entity.SensorWindow;
import com.industryguard.sensor.repository.MachineRepository;
import com.industryguard.sensor.repository.SensorWindowRepository;
import com.industryguard.sensor.service.SensorService;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

import java.util.Collections;
import java.util.List;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
class SensorServiceTest {

    @Mock
    private MachineRepository machineRepository;

    @Mock
    private SensorWindowRepository windowRepository;

    private SensorService sensorService;

    @BeforeEach
    void setUp() {
        sensorService = new SensorService(machineRepository, windowRepository, new ObjectMapper());
    }

    @Test
    void createMachine_persistsAndReturnsMachine() {
        var req = new SensorDtos.CreateMachineRequest("M-01", "Moteur FordA #1", "Atelier A");
        when(machineRepository.findByCode("M-01")).thenReturn(Optional.empty());
        when(machineRepository.save(any(Machine.class))).thenAnswer(inv -> inv.getArgument(0));

        Machine saved = sensorService.createMachine(req);
        assertEquals("M-01", saved.getCode());
        assertEquals("Moteur FordA #1", saved.getName());
        verify(machineRepository).save(any(Machine.class));
    }

    @Test
    void ingestWindow_accepts500PointsAndSerializesPayload() {
        when(windowRepository.save(any(SensorWindow.class))).thenAnswer(inv -> inv.getArgument(0));

        List<Double> values = Collections.nCopies(500, 0.05);
        var req = new SensorDtos.IngestWindowRequest(1L, "VIBRATION", values);
        SensorWindow saved = sensorService.ingestWindow(req);

        assertEquals(1L, saved.getMachineId());
        assertEquals("VIBRATION", saved.getSensorType());
        assertEquals(500, saved.getSampleLength());
        assertNotNull(saved.getPayloadJson());
        verify(windowRepository).save(any(SensorWindow.class));
    }
}
