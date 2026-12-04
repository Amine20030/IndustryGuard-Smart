package com.industryguard.gateway.security;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.time.Instant;
import java.util.Base64;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Utilitaire JWT HS256 (RFC 7519) avec vérification stricte de la longueur du secret (>= 32 octets).
 */
@Component
public class JwtUtil {

    private static final Pattern EXP_PATTERN = Pattern.compile("\"exp\":(\\d+)");
    private static final Pattern SUB_PATTERN = Pattern.compile("\"sub\":\"([^\"]+)\"");
    private static final Pattern ROLE_PATTERN = Pattern.compile("\"role\":\"([^\"]+)\"");

    private final byte[] secretBytes;
    private final long expirationSeconds;

    public JwtUtil(
            @Value("${security.jwt.secret}") String secret,
            @Value("${security.jwt.expiration-seconds:3600}") long expirationSeconds) {
        if (secret == null || secret.getBytes(StandardCharsets.UTF_8).length < 32) {
            throw new IllegalArgumentException(
                    "JWT_SECRET doit contenir au moins 32 octets pour HS256 (fourni via .env).");
        }
        this.secretBytes = secret.getBytes(StandardCharsets.UTF_8);
        this.expirationSeconds = expirationSeconds;
    }

    public String generateToken(String username, String role) {
        long now = Instant.now().getEpochSecond();
        long exp = now + expirationSeconds;
        String header = base64Url("{\"alg\":\"HS256\",\"typ\":\"JWT\"}");
        String payload = base64Url(String.format(
                "{\"sub\":\"%s\",\"role\":\"%s\",\"iat\":%d,\"exp\":%d}",
                username, role, now, exp));
        String signingInput = header + "." + payload;
        String signature = hmacSha256(signingInput);
        return signingInput + "." + signature;
    }

    public boolean isValid(String token) {
        try {
            String[] parts = token.split("\\.");
            if (parts.length != 3) return false;
            String expectedSig = hmacSha256(parts[0] + "." + parts[1]);
            if (!MessageDigest.isEqual(
                    expectedSig.getBytes(StandardCharsets.UTF_8),
                    parts[2].getBytes(StandardCharsets.UTF_8))) {
                return false;
            }
            String payloadJson = decodePayload(parts[1]);
            Matcher m = EXP_PATTERN.matcher(payloadJson);
            if (!m.find()) return false;
            long exp = Long.parseLong(m.group(1));
            return Instant.now().getEpochSecond() < exp;
        } catch (Exception e) {
            return false;
        }
    }

    public String extractSubject(String token) {
        return extractClaim(token, SUB_PATTERN, "unknown");
    }

    public String extractRole(String token) {
        return extractClaim(token, ROLE_PATTERN, "OPERATOR");
    }

    private String extractClaim(String token, Pattern pattern, String defaultVal) {
        String[] parts = token.split("\\.");
        if (parts.length != 3) return defaultVal;
        Matcher m = pattern.matcher(decodePayload(parts[1]));
        return m.find() ? m.group(1) : defaultVal;
    }

    private String decodePayload(String payloadB64) {
        return new String(Base64.getUrlDecoder().decode(payloadB64), StandardCharsets.UTF_8);
    }

    private String base64Url(String raw) {
        return Base64.getUrlEncoder().withoutPadding().encodeToString(raw.getBytes(StandardCharsets.UTF_8));
    }

    private String hmacSha256(String data) {
        try {
            Mac mac = Mac.getInstance("HmacSHA256");
            mac.init(new SecretKeySpec(secretBytes, "HmacSHA256"));
            return Base64.getUrlEncoder().withoutPadding()
                    .encodeToString(mac.doFinal(data.getBytes(StandardCharsets.UTF_8)));
        } catch (Exception e) {
            throw new IllegalStateException("Erreur HMAC-SHA256", e);
        }
    }
}
