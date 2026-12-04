package com.industryguard.gateway.security;

import org.springframework.cloud.gateway.filter.GatewayFilterChain;
import org.springframework.cloud.gateway.filter.GlobalFilter;
import org.springframework.core.Ordered;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ServerWebExchange;
import reactor.core.publisher.Mono;

import java.nio.charset.StandardCharsets;

/**
 * Filtre global JWT + RBAC sur l'API Gateway :
 * - Public : /auth/token, /actuator/health, OPTIONS
 * - Protégé (/api/**) : requiert Bearer JWT valide (sinon 401)
 * - Administration (DELETE ou /api/admin/**) : requiert rôle ADMIN (sinon 403)
 */
@Component
public class JwtAuthFilter implements GlobalFilter, Ordered {

    private final JwtUtil jwtUtil;

    public JwtAuthFilter(JwtUtil jwtUtil) {
        this.jwtUtil = jwtUtil;
    }

    @Override
    public Mono<Void> filter(ServerWebExchange exchange, GatewayFilterChain chain) {
        String path = exchange.getRequest().getURI().getPath();
        HttpMethod method = exchange.getRequest().getMethod();
        if (method == HttpMethod.OPTIONS
                || path.startsWith("/auth/")
                || path.startsWith("/actuator/health")) {
            return chain.filter(exchange);
        }

        String authHeader = exchange.getRequest().getHeaders().getFirst(HttpHeaders.AUTHORIZATION);
        if (authHeader == null || !authHeader.startsWith("Bearer ")) {
            return reject(exchange, HttpStatus.UNAUTHORIZED, "Token JWT manquant");
        }

        String token = authHeader.substring(7);
        if (!jwtUtil.isValid(token)) {
            return reject(exchange, HttpStatus.UNAUTHORIZED, "Token JWT invalide ou expiré");
        }

        String subject = jwtUtil.extractSubject(token);
        String role = jwtUtil.extractRole(token);

        if ((method == HttpMethod.DELETE || path.startsWith("/api/admin/")) && !"ADMIN".equals(role)) {
            return reject(exchange, HttpStatus.FORBIDDEN, "Rôle ADMIN requis pour cette opération");
        }

        var mutated = exchange.getRequest().mutate()
                .header("X-Authenticated-User", subject)
                .header("X-Authenticated-Role", role)
                .build();
        return chain.filter(exchange.mutate().request(mutated).build());
    }

    private Mono<Void> reject(ServerWebExchange exchange, HttpStatus status, String message) {
        exchange.getResponse().setStatusCode(status);
        exchange.getResponse().getHeaders().setContentType(MediaType.APPLICATION_JSON);
        byte[] body = ("{\"error\":\"" + message + "\"}").getBytes(StandardCharsets.UTF_8);
        return exchange.getResponse().writeWith(
                Mono.just(exchange.getResponse().bufferFactory().wrap(body)));
    }

    @Override
    public int getOrder() {
        return -100;
    }
}
