package com.industryguard.gateway.security;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.security.crypto.bcrypt.BCryptPasswordEncoder;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RestController;
import reactor.core.publisher.Mono;

import java.util.Map;

/**
 * Authentification minimale par utilisateurs de démonstration hachés en BCrypt
 * (rôles OPERATOR et ADMIN). Les identifiants proviennent exclusivement des variables d'environnement (.env).
 * Mode démonstration académique : en production, déléguer à un IdP (Keycloak / OAuth2).
 */
@RestController
public class AuthController {

    private record UserRecord(String passwordHash, String role) {}

    private final JwtUtil jwtUtil;
    private final BCryptPasswordEncoder encoder = new BCryptPasswordEncoder();
    private final Map<String, UserRecord> users;

    public AuthController(
            JwtUtil jwtUtil,
            @Value("${security.jwt.demo-user:operator}") String operatorUser,
            @Value("${security.jwt.demo-password}") String operatorPassword,
            @Value("${security.jwt.admin-user:admin}") String adminUser,
            @Value("${security.jwt.admin-password}") String adminPassword) {
        this.jwtUtil = jwtUtil;
        this.users = Map.of(
                operatorUser, new UserRecord(encoder.encode(operatorPassword), "OPERATOR"),
                adminUser, new UserRecord(encoder.encode(adminPassword), "ADMIN")
        );
    }

    public record LoginRequest(String username, String password) {}

    @PostMapping("/auth/token")
    public Mono<ResponseEntity<Map<String, Object>>> login(@RequestBody LoginRequest req) {
        if (req == null || req.username() == null || req.password() == null) {
            return Mono.just(ResponseEntity.status(HttpStatus.UNAUTHORIZED)
                    .body(Map.of("error", "Identifiants manquants")));
        }
        UserRecord user = users.get(req.username());
        if (user != null && encoder.matches(req.password(), user.passwordHash())) {
            String token = jwtUtil.generateToken(req.username(), user.role());
            return Mono.just(ResponseEntity.ok(Map.of(
                    "access_token", token,
                    "token_type", "Bearer",
                    "role", user.role()
            )));
        }
        return Mono.just(ResponseEntity.status(HttpStatus.UNAUTHORIZED)
                .body(Map.of("error", "Identifiants invalides")));
    }
}
