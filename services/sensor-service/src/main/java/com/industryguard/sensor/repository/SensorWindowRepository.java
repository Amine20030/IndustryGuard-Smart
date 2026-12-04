package com.industryguard.sensor.repository;

import com.industryguard.sensor.entity.SensorWindow;
import org.springframework.data.jpa.repository.JpaRepository;
import java.util.List;

public interface SensorWindowRepository extends JpaRepository<SensorWindow, Long> {
    List<SensorWindow> findTop20ByMachineIdOrderByCapturedAtDesc(Long machineId);
}

