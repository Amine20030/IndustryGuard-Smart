package com.industryguard.monitoring.repository;

import com.industryguard.monitoring.entity.Alert;
import org.springframework.data.jpa.repository.JpaRepository;
import java.util.List;
import java.util.UUID;

public interface AlertRepository extends JpaRepository<Alert, UUID> {
    List<Alert> findByAcknowledgedFalseOrderByCreatedAtDesc();
    List<Alert> findTop50ByOrderByCreatedAtDesc();
}

