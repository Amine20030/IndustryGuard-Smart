package com.industryguard.gateway;

import com.industryguard.gateway.security.AuthController;
import com.industryguard.gateway.security.JwtAuthFilter;
import com.industryguard.gateway.security.JwtUtil;
import org.junit.jupiter.api.Test;
import org.springframework.cloud.gateway.filter.GatewayFilterChain;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.mock.http.server.reactive.MockServerHttpRequest;
import org.springframework.mock.web.server.MockServerWebExchange;
import reactor.core.publisher.Mono;

import static org.junit.jupiter.api.Assertions.*;

class JwtUtilTest {

    private static final String SECRET = "super-secret-key-for-industryguard-tests-32chars";

    @Test
    void shortSecret_isRejected() {
        assertThrows(IllegalArgumentException.class, () -> new JwtUtil("too-short", 3600));
    }

    @Test
    void generateAndValidateToken_succeeds() {
        JwtUtil jwt = new JwtUtil(SECRET, 3600);
        String token = jwt.generateToken("operator", "OPERATOR");

        assertTrue(jwt.isValid(token));
        assertEquals("operator", jwt.extractSubject(token));
        assertEquals("OPERATOR", jwt.extractRole(token));
    }

    @Test
    void tamperedAndExpiredTokens_areRejected() {
        JwtUtil jwt = new JwtUtil(SECRET, 3600);
        String token = jwt.generateToken("operator", "OPERATOR");
        assertFalse(jwt.isValid(token + "x"));

        JwtUtil expiredJwt = new JwtUtil(SECRET, -10);
        assertFalse(expiredJwt.isValid(expiredJwt.generateToken("operator", "OPERATOR")));
    }

    @Test
    void authController_verifiesBcryptCredentialsAndRoles() {
        JwtUtil jwt = new JwtUtil(SECRET, 3600);
        AuthController auth = new AuthController(jwt, "operator", "op-pass-123", "admin", "adm-pass-456");

        var okOp = auth.login(new AuthController.LoginRequest("operator", "op-pass-123")).block();
        assertNotNull(okOp);
        assertEquals(HttpStatus.OK, okOp.getStatusCode());
        assertEquals("OPERATOR", okOp.getBody().get("role"));

        var bad = auth.login(new AuthController.LoginRequest("operator", "wrong")).block();
        assertNotNull(bad);
        assertEquals(HttpStatus.UNAUTHORIZED, bad.getStatusCode());
    }

    @Test
    void filter_enforces401And403Rbac() {
        JwtUtil jwt = new JwtUtil(SECRET, 3600);
        JwtAuthFilter filter = new JwtAuthFilter(jwt);
        GatewayFilterChain okChain = exchange -> {
            exchange.getResponse().setStatusCode(HttpStatus.OK);
            return Mono.empty();
        };

        // 1. Sans jeton -> 401
        var exNoToken = MockServerWebExchange.from(MockServerHttpRequest.get("/api/monitoring/alerts").build());
        filter.filter(exNoToken, okChain).block();
        assertEquals(HttpStatus.UNAUTHORIZED, exNoToken.getResponse().getStatusCode());

        // 2. Jeton falsifié -> 401
        var exBad = MockServerWebExchange.from(MockServerHttpRequest.get("/api/monitoring/alerts")
                .header(HttpHeaders.AUTHORIZATION, "Bearer invalid.jwt.token").build());
        filter.filter(exBad, okChain).block();
        assertEquals(HttpStatus.UNAUTHORIZED, exBad.getResponse().getStatusCode());

        // 3. OPERATOR sur DELETE -> 403 Forbidden
        String opToken = jwt.generateToken("operator", "OPERATOR");
        var exForbidden = MockServerWebExchange.from(MockServerHttpRequest.delete("/api/sensors/machines/1")
                .header(HttpHeaders.AUTHORIZATION, "Bearer " + opToken).build());
        filter.filter(exForbidden, okChain).block();
        assertEquals(HttpStatus.FORBIDDEN, exForbidden.getResponse().getStatusCode());

        // 4. ADMIN sur DELETE -> 200 OK
        String adminToken = jwt.generateToken("admin", "ADMIN");
        var exAdmin = MockServerWebExchange.from(MockServerHttpRequest.delete("/api/sensors/machines/1")
                .header(HttpHeaders.AUTHORIZATION, "Bearer " + adminToken).build());
        filter.filter(exAdmin, okChain).block();
        assertEquals(HttpStatus.OK, exAdmin.getResponse().getStatusCode());
    }
}
