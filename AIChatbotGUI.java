import javax.swing.*;
import javax.swing.border.TitledBorder;
import java.awt.*;
import java.time.LocalDate;
import java.time.LocalTime;
import java.time.format.DateTimeFormatter;
import java.util.*;
import java.util.List;


public class AIChatbotGUI extends JFrame {

    // ----- Chat UI -----
    private JTextArea chatArea;
    private JTextField inputField;
    private JButton sendButton;

    // ----- Train UI -----
    private JTextField trainQField;
    private JTextArea trainAField;
    private JButton trainButton;
    private JLabel statusLabel;

    // ----- NLP / Model -----
    private final Set<String> stopwords = new HashSet<>();
    private final List<FAQ> knowledgeBase = new ArrayList<>();
    private final Map<String, Integer> vocabIndex = new HashMap<>();
    private double[] idf;                  // IDF vector
    private double[][] docTFIDF;           // FAQ TF-IDF matrix aligned with vocabIndex

    // Confidence thresholds
    private static final double HIGH_CONF = 0.45;  // confident match
    private static final double LOW_CONF  = 0.25;  // weak match (will show best effort)

    public AIChatbotGUI() {
        super("🤖 AI Chatbot (Java, NLP, TF-IDF)");
        initStopwords();
        initDefaultKnowledge();
        rebuildModel(); // builds vocab, IDF, and doc vectors

        // ---------- Build GUI ----------
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setSize(950, 600);
        setLocationRelativeTo(null);
        setLayout(new BorderLayout(10, 10));

        // Chat panel
        chatArea = new JTextArea();
        chatArea.setEditable(false);
        chatArea.setLineWrap(true);
        chatArea.setWrapStyleWord(true);
        JScrollPane chatScroll = new JScrollPane(chatArea);
        chatScroll.setBorder(new TitledBorder("Chat"));
        add(chatScroll, BorderLayout.CENTER);

        // Input panel
        JPanel inputPanel = new JPanel(new BorderLayout(8, 8));
        inputField = new JTextField();
        sendButton = new JButton("Send");
        inputPanel.add(inputField, BorderLayout.CENTER);
        inputPanel.add(sendButton, BorderLayout.EAST);
        add(inputPanel, BorderLayout.SOUTH);

        // Train panel (right side)
        JPanel trainPanel = new JPanel();
        trainPanel.setLayout(new GridBagLayout());
        trainPanel.setBorder(new TitledBorder("Teach the Bot (Add FAQ)"));
        GridBagConstraints gbc = new GridBagConstraints();
        gbc.insets = new Insets(6, 6, 6, 6);
        gbc.fill = GridBagConstraints.HORIZONTAL;
        gbc.weightx = 1;

        JLabel qLabel = new JLabel("Question:");
        gbc.gridx = 0; gbc.gridy = 0;
        trainPanel.add(qLabel, gbc);

        trainQField = new JTextField();
        gbc.gridx = 0; gbc.gridy = 1;
        trainPanel.add(trainQField, gbc);

        JLabel aLabel = new JLabel("Answer:");
        gbc.gridx = 0; gbc.gridy = 2;
        trainPanel.add(aLabel, gbc);

        trainAField = new JTextArea(6, 20);
        trainAField.setLineWrap(true);
        trainAField.setWrapStyleWord(true);
        JScrollPane aScroll = new JScrollPane(trainAField);
        gbc.gridx = 0; gbc.gridy = 3; gbc.weighty = 1; gbc.fill = GridBagConstraints.BOTH;
        trainPanel.add(aScroll, gbc);

        trainButton = new JButton("Add to Knowledge Base");
        gbc.gridx = 0; gbc.gridy = 4; gbc.weighty = 0; gbc.fill = GridBagConstraints.HORIZONTAL;
        trainPanel.add(trainButton, gbc);

        statusLabel = new JLabel("Ready");
        gbc.gridx = 0; gbc.gridy = 5;
        trainPanel.add(statusLabel, gbc);

        add(trainPanel, BorderLayout.EAST);

        // Welcome message
        appendBot("Hello! I’m your AI assistant. Ask me anything.\n"
                + "Try: 'hi', 'what is AI', 'how to train you', 'what is polymorphism', 'time', or add new FAQs ➜ right panel.");

        // Listeners
        sendButton.addActionListener(e -> onSend());
        inputField.addActionListener(e -> onSend());
        trainButton.addActionListener(e -> onTrain());

        // Keyboard focus
        SwingUtilities.invokeLater(() -> inputField.requestFocusInWindow());
    }

    // ----- Event handlers -----
    private void onSend() {
        String userText = inputField.getText().trim();
        if (userText.isEmpty()) return;
        appendUser(userText);
        inputField.setText("");

        String reply = generateReply(userText);
        appendBot(reply);
    }

    private void onTrain() {
        String q = trainQField.getText().trim();
        String a = trainAField.getText().trim();
        if (q.isEmpty() || a.isEmpty()) {
            JOptionPane.showMessageDialog(this, "Please provide both Question and Answer.", "Missing Data", JOptionPane.WARNING_MESSAGE);
            return;
        }
        knowledgeBase.add(new FAQ(q, a));
        rebuildModel();
        statusLabel.setText("Trained on 1 new Q/A. Total FAQs: " + knowledgeBase.size());
        trainQField.setText("");
        trainAField.setText("");
        JOptionPane.showMessageDialog(this, "New FAQ added and model updated!", "Success", JOptionPane.INFORMATION_MESSAGE);
    }

    // ----- Chat logic -----
    private String generateReply(String userText) {
        // 1) Rule-based quick intents
        String rule = ruleBasedAnswer(userText);
        if (rule != null) return rule;

        // 2) FAQ retrieval via TF-IDF + cosine similarity
        RetrievalResult rr = bestFAQ(userText);
        if (rr == null || rr.index < 0) {
            return "I’m not sure yet. You can teach me using the panel on the right!";
        }

        String answer = knowledgeBase.get(rr.index).answer;
        if (rr.similarity >= HIGH_CONF) {
            return answer;
        } else if (rr.similarity >= LOW_CONF) {
            return answer + "\n\n(Guess based on similarity " + String.format(Locale.US, "%.2f", rr.similarity) + ")";
        } else {
            return "Hmm, I don’t know that yet.\nTip: add this as a new FAQ on the right and ask again.";
        }
    }

    // Basic rule-based intents via regex/keywords
    private String ruleBasedAnswer(String text) {
        String s = text.toLowerCase(Locale.US).trim();

        // Greeting
        if (s.matches(".*\\b(hi|hello|hey|assalam|salam|salaam)\\b.*")) {
            return "Hi! 👋 How can I help you today?";
        }

        // Thanks
        if (s.matches(".*\\b(thanks|thank you|shukriya)\\b.*")) {
            return "You’re welcome! 🙂";
        }

        // Name
        if (s.matches(".*\\b(name|who are you|what are you)\\b.*")) {
            return "I’m a Java-based AI Chatbot using simple NLP + TF-IDF retrieval.";
        }

        // Time
        if (s.matches(".*\\b(time)\\b.*")) {
            String t = LocalTime.now().format(DateTimeFormatter.ofPattern("HH:mm:ss"));
            return "Current time is " + t + ".";
        }

        // Date
        if (s.matches(".*\\b(date|day|today)\\b.*")) {
            String d = LocalDate.now().format(DateTimeFormatter.ofPattern("yyyy-MM-dd"));
            return "Today is " + d + ".";
        }

        // Goodbye
        if (s.matches(".*\\b(bye|goodbye|khuda hafiz|allah hafiz)\\b.*")) {
            return "Goodbye! 👋 Have a great day.";
        }

        return null; // fall back to FAQ retrieval
        }

    // ----- Retrieval model (TF-IDF + cosine) -----
    private RetrievalResult bestFAQ(String query) {
        if (knowledgeBase.isEmpty() || vocabIndex.isEmpty() || idf == null || docTFIDF == null) return null;

        double[] qVec = toTFIDFVector(query);

        int bestIdx = -1;
        double bestSim = -1.0;
        for (int i = 0; i < knowledgeBase.size(); i++) {
            double sim = cosine(qVec, docTFIDF[i]);
            if (sim > bestSim) {
                bestSim = sim;
                bestIdx = i;
            }
        }
        RetrievalResult rr = new RetrievalResult();
        rr.index = bestIdx;
        rr.similarity = bestSim;
        return rr;
    }

    private void rebuildModel() {
        vocabIndex.clear();

        // Build vocabulary from all FAQs
        int index = 0;
        List<List<String>> tokenizedDocs = new ArrayList<>();
        for (FAQ faq : knowledgeBase) {
            List<String> toks = preprocess(faq.question);
            tokenizedDocs.add(toks);
            for (String tok : toks) {
                if (!vocabIndex.containsKey(tok)) {
                    vocabIndex.put(tok, index++);
                }
            }
        }

        int V = vocabIndex.size();
        int D = knowledgeBase.size();
        if (V == 0 || D == 0) {
            idf = null;
            docTFIDF = null;
            return;
        }

        // Document-term counts
        int[][] counts = new int[D][V];
        for (int d = 0; d < D; d++) {
            for (String tok : tokenizedDocs.get(d)) {
                Integer vi = vocabIndex.get(tok);
                if (vi != null) counts[d][vi]++;
            }
        }

        // DF and IDF
        int[] df = new int[V];
        for (int v = 0; v < V; v++) {
            for (int d = 0; d < D; d++) {
                if (counts[d][v] > 0) df[v]++;
            }
        }
        idf = new double[V];
        for (int v = 0; v < V; v++) {
            // +1 smoothing for safety
            idf[v] = Math.log((D + 1.0) / (df[v] + 1.0)) + 1.0;
        }

        // TF-IDF for each doc
        docTFIDF = new double[D][V];
        for (int d = 0; d < D; d++) {
            int totalTerms = tokenizedDocs.get(d).size();
            if (totalTerms == 0) continue;
            for (int v = 0; v < V; v++) {
                double tf = counts[d][v] / (double) totalTerms;
                docTFIDF[d][v] = tf * idf[v];
            }
            normalize(docTFIDF[d]);
        }
    }

    private double[] toTFIDFVector(String text) {
        List<String> toks = preprocess(text);
        int V = vocabIndex.size();
        double[] vec = new double[V];
        if (V == 0 || toks.isEmpty() || idf == null) return vec;

        Map<Integer, Integer> freq = new HashMap<>();
        for (String t : toks) {
            Integer idx = vocabIndex.get(t);
            if (idx != null) freq.put(idx, freq.getOrDefault(idx, 0) + 1);
        }

        int total = toks.size();
        if (total == 0) return vec;

        for (Map.Entry<Integer, Integer> e : freq.entrySet()) {
            int i = e.getKey();
            double tf = e.getValue() / (double) total;
            vec[i] = tf * idf[i];
        }
        normalize(vec);
        return vec;
    }

    private static void normalize(double[] v) {
        double sumSq = 0.0;
        for (double x : v) sumSq += x * x;
        double norm = Math.sqrt(sumSq);
        if (norm == 0) return;
        for (int i = 0; i < v.length; i++) v[i] /= norm;
    }

    private static double cosine(double[] a, double[] b) {
        double dot = 0.0;
        int n = Math.min(a.length, b.length);
        for (int i = 0; i < n; i++) dot += a[i] * b[i];
        return dot;
    }

    // ----- NLP helpers -----
    private List<String> preprocess(String text) {
        List<String> out = new ArrayList<>();
        String[] raw = text.toLowerCase(Locale.US).split("[^a-z0-9]+");
        for (String token : raw) {
            if (token.isEmpty()) continue;
            if (stopwords.contains(token)) continue;
            token = lightStem(token);
            if (!token.isEmpty() && !stopwords.contains(token)) out.add(token);
        }
        return out;
    }

    // ultra-light stemming to reduce variance
    private String lightStem(String w) {
        if (w.length() > 4 && w.endsWith("ing")) return w.substring(0, w.length() - 3);
        if (w.length() > 3 && w.endsWith("ed"))  return w.substring(0, w.length() - 2);
        if (w.length() > 3 && w.endsWith("es"))  return w.substring(0, w.length() - 2);
        if (w.length() > 2 && w.endsWith("s"))   return w.substring(0, w.length() - 1);
        return w;
    }

    private void initStopwords() {
        String[] sw = ("a an the and or but if then than to from for of on in out with without into above below over under " +
                "is am are was were be been being do does did doing have has had having can could may might shall should will would " +
                "i you he she it we they me him her them my your our their mine yours ours theirs this that these those what which who whom " +
                "at by as not no yes how why where when").split("\\s+");
        stopwords.addAll(Arrays.asList(sw));
    }

    private void initDefaultKnowledge() {
        // A small seed FAQ set (you can add more from the UI)
        knowledgeBase.add(new FAQ("what is artificial intelligence",
                "Artificial Intelligence (AI) is the field of building systems that can perform tasks requiring human-like intelligence—such as learning, reasoning, and perception."));
        knowledgeBase.add(new FAQ("what is machine learning",
                "Machine Learning is a subset of AI that enables systems to learn patterns from data and improve performance without being explicitly programmed for each rule."));
        knowledgeBase.add(new FAQ("difference between ai and ml",
                "AI is the broader goal of intelligent behavior; ML is one approach within AI that learns from data to achieve that behavior."));
        knowledgeBase.add(new FAQ("what is nlp",
                "NLP (Natural Language Processing) is how computers understand, interpret, and generate human language."));
        knowledgeBase.add(new FAQ("how to train this chatbot",
                "Use the 'Teach the Bot' panel on the right: add a Question and its Answer, press 'Add to Knowledge Base'. I’ll learn it instantly."));
        knowledgeBase.add(new FAQ("what is polymorphism in oop",
                "Polymorphism allows one interface to be used for different underlying forms (data types), enabling method overriding and dynamic dispatch."));
        knowledgeBase.add(new FAQ("what is inheritance in oop",
                "Inheritance lets a class acquire properties and behavior of another class, promoting code reuse and hierarchical relationships."));
        knowledgeBase.add(new FAQ("how to clear conversation",
                "Close and reopen the app to start a fresh session. (This simple demo does not persist chat logs.)"));
    }

    // ----- UI helpers -----
    private void appendUser(String msg) {
        chatArea.append("You: " + msg + "\n");
        scrollToBottom();
    }

    private void appendBot(String msg) {
        chatArea.append("Bot: " + msg + "\n\n");
        scrollToBottom();
    }

    private void scrollToBottom() {
        chatArea.setCaretPosition(chatArea.getDocument().getLength());
    }

    // ----- Data classes -----
    private static class FAQ {
        final String question;
        final String answer;
        FAQ(String q, String a) { this.question = q; this.answer = a; }
    }

    private static class RetrievalResult {
        int index;
        double similarity;
    }

    // ----- main -----
    public static void main(String[] args) {
        SwingUtilities.invokeLater(() -> new AIChatbotGUI().setVisible(true));
    }
}
