package com.industryguard.monitoring.repository;

import com.industryguard.monitoring.entity.InferenceRecord;
import org.springframework.data.jpa.repository.JpaRepository;
import java.util.List;
import java.util.UUID;

public interface InferenceRecordRepository extends JpaRepository<InferenceRecord, UUID> {
    List<InferenceRecord> findTop50ByOrderByCreatedAtDesc();
    List<InferenceRecord> findByMachineCodeOrderByCreatedAtDesc(String machineCode);
}

