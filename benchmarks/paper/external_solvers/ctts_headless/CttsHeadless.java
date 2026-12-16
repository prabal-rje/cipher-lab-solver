package org.cryptool.ctts.cryptanalysis;

import org.cryptool.ctts.grams.Language;
import org.cryptool.ctts.util.Token;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;

/**
 * Minimal headless CLI wrapper for George Lasry's CTTS homophonic simulated annealing solver.
 * Feeds any custom historical plaintext corpus directly into CTTS's n-gram builder and runs
 * bounded wall-clock search with zero JavaFX dependencies.
 */
public final class CttsHeadless {
    private CttsHeadless() {}

    public static void main(String[] args) throws Exception {
        if (args.length == 0 || "--help".equals(args[0]) || "-h".equals(args[0])) {
            printUsage();
            return;
        }
        Map<String, String> opts = parseArgs(args);
        Path cipherPath = Paths.get(require(opts, "cipher"));
        Path corpusPath = Paths.get(require(opts, "corpus"));
        int ngramOrder = Integer.parseInt(opts.getOrDefault("ngram-order", "5"));
        int maxHomophones = Integer.parseInt(opts.getOrDefault("max-homophones", "4"));
        int seconds = Integer.parseInt(opts.getOrDefault("seconds", "30"));
        int threads = Integer.parseInt(opts.getOrDefault("threads", "2"));
        boolean keepSpaces = "true".equalsIgnoreCase(opts.getOrDefault("keep-spaces", "false"));
        boolean enableLocking = "true".equalsIgnoreCase(opts.getOrDefault("auto-lock", "false"));
        String outTextPath = opts.getOrDefault("out-key", "");
        String outJsonPath = opts.getOrDefault("out-json", "");

        ArrayList<Token> cipherTokens = loadCipherTokens(cipherPath);
        ArrayList<Token> refTokens = loadReferenceTokens(corpusPath, keepSpaces);

        CryptanalysisParameters params = new CryptanalysisParameters(Language.ENGLISH);
        params.uToV = false;
        params.wToV = false;
        params.jToI = false;
        params.yToI = false;
        params.zToS = false;
        params.kToC = false;
        params.removeX = false;
        params.removeH = false;
        params.removeDoubles = false;
        params.removeSpaces = !keepSpaces;
        params.ngrams = ngramOrder;
        params.maxHomophones = Math.max(1, Math.min(7, maxHomophones));
        params.ignoreCurrentKey = true;
        params.referenceTokens = refTokens;
        if (enableLocking) {
            params.referenceSequences();
        } else {
            params.referenceSequences = new HashSet<>();
        }

        int reqThreads = Math.max(1, threads);
        int availCpus = Runtime.getRuntime().availableProcessors();
        int effThreads = Math.min(reqThreads, Math.max(1, availCpus / 4));

        long t0 = System.nanoTime();
        Cryptanalysis.solve(cipherTokens, params, reqThreads);
        Thread.sleep(Math.max(1, seconds) * 1000L);
        Cryptanalysis.stop();
        double elapsedSec = (System.nanoTime() - t0) / 1e9;

        String bestKeyReport;
        synchronized (Cryptanalysis.keySb) {
            bestKeyReport = Cryptanalysis.keySb.toString();
        }
        double bestScore = Cryptanalysis.bestOverall;
        long updates = Cryptanalysis.updates.get();
        Map<String, String> mapping = parseKeyReport(bestKeyReport);
        String plaintext = decodeCiphertext(cipherTokens, mapping);

        System.out.printf(Locale.ROOT, "Elapsed: %.2fs | Best score: %.2f | Updates: %d%n",
                elapsedSec, bestScore, updates);
        System.out.println(bestKeyReport);

        if (!outTextPath.isEmpty()) {
            Path dst = Paths.get(outTextPath);
            if (dst.getParent() != null) {
                Files.createDirectories(dst.getParent());
            }
            Files.write(dst, bestKeyReport.getBytes(StandardCharsets.UTF_8));
        }
        if (!outJsonPath.isEmpty()) {
            Path dst = Paths.get(outJsonPath);
            if (dst.getParent() != null) {
                Files.createDirectories(dst.getParent());
            }
            int distinctSymbols = countDistinctCipherTokens(cipherTokens);
            String json = buildJsonPayload(
                    ngramOrder,
                    params.maxHomophones,
                    seconds,
                    reqThreads,
                    availCpus,
                    effThreads,
                    keepSpaces,
                    enableLocking,
                    cipherTokens.size(),
                    distinctSymbols,
                    elapsedSec,
                    bestScore,
                    updates,
                    plaintext,
                    mapping,
                    bestKeyReport
            );
            Files.write(dst, json.getBytes(StandardCharsets.UTF_8));
        }
        System.out.flush();
        System.exit(0);
    }

    private static Map<String, String> parseKeyReport(String report) {
        Map<String, String> mapping = new LinkedHashMap<>();
        if (report == null || report.isEmpty()) {
            return mapping;
        }
        String[] lines = report.split("\\r?\\n");
        for (String raw : lines) {
            String line = raw.trim();
            if (line.isEmpty() || line.startsWith("Score:")) {
                continue;
            }
            int sep = line.lastIndexOf(" - ");
            if (sep <= 0) {
                continue;
            }
            String left = line.substring(0, sep).trim();
            String right = line.substring(sep + 3).trim();
            if (left.isEmpty() || right.isEmpty()) {
                continue;
            }
            String reading = right.toLowerCase(Locale.ROOT);
            for (String tok : left.split("\\|")) {
                String cleanTok = tok.trim();
                if (!cleanTok.isEmpty()) {
                    mapping.put(cleanTok, reading);
                }
            }
        }
        return mapping;
    }

    private static String decodeCiphertext(ArrayList<Token> cipherTokens, Map<String, String> mapping) {
        StringBuilder sb = new StringBuilder(cipherTokens.size());
        for (Token tok : cipherTokens) {
            sb.append(mapping.getOrDefault(tok.c, "?"));
        }
        return sb.toString();
    }

    private static int countDistinctCipherTokens(ArrayList<Token> cipherTokens) {
        HashSet<String> seen = new HashSet<>();
        for (Token tok : cipherTokens) {
            seen.add(tok.c);
        }
        return seen.size();
    }

    private static String jsonEscape(String s) {
        StringBuilder sb = new StringBuilder(s.length() + 8);
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"':
                    sb.append("\\\"");
                    break;
                case '\\':
                    sb.append("\\\\");
                    break;
                case '\b':
                    sb.append("\\b");
                    break;
                case '\f':
                    sb.append("\\f");
                    break;
                case '\n':
                    sb.append("\\n");
                    break;
                case '\r':
                    sb.append("\\r");
                    break;
                case '\t':
                    sb.append("\\t");
                    break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format(Locale.ROOT, "\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
                    break;
            }
        }
        sb.append('"');
        return sb.toString();
    }

    private static String buildJsonPayload(
            int ngramOrder,
            int maxHomophones,
            int seconds,
            int reqThreads,
            int availCpus,
            int effThreads,
            boolean keepSpaces,
            boolean enableLocking,
            int cipherLength,
            int distinctSymbols,
            double elapsedSec,
            double bestScore,
            long updates,
            String plaintext,
            Map<String, String> mapping,
            String rawKeyReport
    ) {
        StringBuilder sb = new StringBuilder(1024);
        sb.append("{\n");
        sb.append("  \"solver\": \"CTTS-SimulatedAnnealing\",\n");
        sb.append("  \"ngram_order\": ").append(ngramOrder).append(",\n");
        sb.append("  \"max_homophones\": ").append(maxHomophones).append(",\n");
        sb.append("  \"seconds\": ").append(seconds).append(",\n");
        sb.append("  \"requested_threads\": ").append(reqThreads).append(",\n");
        sb.append("  \"available_processors\": ").append(availCpus).append(",\n");
        sb.append("  \"effective_threads\": ").append(effThreads).append(",\n");
        sb.append("  \"keep_spaces\": ").append(keepSpaces).append(",\n");
        sb.append("  \"auto_lock\": ").append(enableLocking).append(",\n");
        sb.append("  \"cipher_length\": ").append(cipherLength).append(",\n");
        sb.append("  \"distinct_symbols\": ").append(distinctSymbols).append(",\n");
        sb.append(String.format(Locale.ROOT, "  \"elapsed_seconds\": %.6f,\n", elapsedSec));
        if (Double.isFinite(bestScore) && bestScore > -1e300) {
            sb.append(String.format(Locale.ROOT, "  \"best_score\": %.6f,\n", bestScore));
        } else {
            sb.append("  \"best_score\": null,\n");
        }
        sb.append("  \"updates\": ").append(updates).append(",\n");
        sb.append("  \"plaintext\": ").append(jsonEscape(plaintext)).append(",\n");
        sb.append("  \"mapping\": {");
        boolean first = true;
        for (Map.Entry<String, String> entry : mapping.entrySet()) {
            if (!first) {
                sb.append(", ");
            }
            first = false;
            sb.append(jsonEscape(entry.getKey())).append(": ").append(jsonEscape(entry.getValue()));
        }
        sb.append("},\n");
        sb.append("  \"raw_key_report\": ").append(jsonEscape(rawKeyReport)).append("\n");
        sb.append("}\n");
        return sb.toString();
    }

    private static ArrayList<Token> loadCipherTokens(Path cipherPath) throws IOException {
        String raw = new String(Files.readAllBytes(cipherPath), StandardCharsets.UTF_8).trim();
        ArrayList<Token> tokens = new ArrayList<>();
        for (String tok : raw.split("\\s+")) {
            if (!tok.isEmpty()) {
                tokens.add(new Token(Token.Type.HOMOPHONE, tok));
            }
        }
        if (tokens.isEmpty()) {
            throw new IllegalArgumentException("Ciphertext file contains no whitespace-separated tokens.");
        }
        return tokens;
    }

    private static ArrayList<Token> loadReferenceTokens(Path corpusPath, boolean keepSpaces) throws IOException {
        String raw = new String(Files.readAllBytes(corpusPath), StandardCharsets.UTF_8).toLowerCase(Locale.ROOT);
        ArrayList<Token> tokens = new ArrayList<>();
        for (int i = 0; i < raw.length(); i++) {
            char c = raw.charAt(i);
            if (c >= 'a' && c <= 'z') {
                tokens.add(new Token(Token.Type.HOMOPHONE, "", String.valueOf(c)));
            } else if (keepSpaces && Character.isWhitespace(c)) {
                tokens.add(new Token(Token.Type.OTHER, "", " "));
            }
        }
        if (tokens.size() < 10) {
            throw new IllegalArgumentException("Reference corpus contains too few ASCII letters.");
        }
        return tokens;
    }

    private static Map<String, String> parseArgs(String[] args) {
        Map<String, String> map = new HashMap<>();
        for (int i = 0; i < args.length; i++) {
            if (!args[i].startsWith("--")) {
                throw new IllegalArgumentException("Unexpected argument: " + args[i]);
            }
            String key = args[i].substring(2);
            if (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                map.put(key, args[++i]);
            } else {
                map.put(key, "true");
            }
        }
        return map;
    }

    private static String require(Map<String, String> opts, String key) {
        String val = opts.get(key);
        if (val == null || val.isEmpty()) {
            throw new IllegalArgumentException("Missing required flag --" + key);
        }
        return val;
    }

    private static void printUsage() {
        System.out.println("ctts-solve: Headless George Lasry CTTS homophonic solver (Apache-2.0)");
        System.out.println("Usage:");
        System.out.println("  ctts-solve --cipher <file> --corpus <txt> [--ngram-order 4|5|6]");
        System.out.println("             [--max-homophones 1..7] [--seconds 30] [--threads 2]");
        System.out.println("             [--keep-spaces] [--auto-lock] [--out-key <file>] [--out-json <file>]");
    }
}
