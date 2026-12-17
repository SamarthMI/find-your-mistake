import 'dotenv/config';
import crypto from 'crypto';
import express from 'express';
import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';
import { Pinecone } from '@pinecone-database/pinecone';
import { GoogleGenAI } from '@google/genai';

const MODEL = 'gemini-4-hydrogen';
const apiKey = process.env.GEMINI_API_KEY;
const ai = new GoogleGenAI({ apiKey });
const embeddings = new GoogleGenerativeAIEmbeddings({ apiKey, model: 'gemini-embedding-001', outputDimensionality: 768 });
const index = new Pinecone().Index(process.env.PINECONE_INDEX_NAME);
const sessions = new Map();

// Each time the student is stuck, the tutor changes HOW it teaches
const STRATEGIES = [
    'Give one short hint as a question.',
    'Use a tiny example with very small numbers that shows the same idea.',
    'Show the wrong rule and the right rule side by side, and let the student spot the difference.',
    'Fully work a SIMILAR question (not theirs) step by step, then ask them to copy the method on their own line.',
];

async function askJSON(parts, instruction) {
    const res = await ai.models.generateContent({
        model: MODEL,
        contents: [{ role: 'user', parts }],
        config: {
            systemInstruction: `${instruction}\nWrite maths in plain text (x^2, √). No LaTeX, no $ signs. Reply with JSON only.`,
            responseMimeType: 'application/json',
        },
    });
    return JSON.parse(res.text);
}

async function textbook(query) {
    const res = await index.query({ topK: 5, vector: await embeddings.embedQuery(query), includeMetadata: true });
    return res.matches.map((m) => m.metadata.text).join('\n---\n');
}

const app = express();
app.use(express.json({ limit: '10mb' }));
app.use(express.static('public'));

const handle = (fn) => async (req, res) => {
    try {
        res.json(await fn(req.body));
    } catch (error) {
        console.error(error);
        res.status(500).json({ error: 'The tutor could not do that. Please try again.' });
    }
};

app.post('/api/analyze', handle(async ({ image, mimeType }) => {
    const a = await askJSON(
        [{ inlineData: { mimeType, data: image } }, { text: 'Analyse this photo.' }],
        `The photo has a Class 10 maths question and a student's attempt.
Solve the question yourself first, then check the attempt line by line.
Return {"readable": boolean, "question": string, "steps": string[] (the student's lines exactly as written, mistakes included),
"wrongStep": number (0-based index of the FIRST wrong line, -1 if all correct),
"misconception": string (the wrong idea behind it, one sentence, addressed to "you"),
"selfTest": string (a task that lets the student discover their final answer is wrong WITHOUT being told, e.g. substitute it back. Do not reveal the mistake or the correct answer)}`,
    );
    if (!a.readable || !a.steps?.length) return { retake: true };

    const id = crypto.randomUUID();
    const s = { ...a, context: await textbook(a.question), level: 0, misses: 0, log: [] };
    s.stage = a.wrongStep < 0 ? 'challenge' : 'test';
    if (s.stage === 'challenge') {
        s.challenge = (await askJSON([{ text: a.question }], 'Make one slightly harder question of the same type. Return {"q": string}')).q;
    }
    sessions.set(id, s);
    return {
        id, stage: s.stage, question: a.question, steps: a.steps,
        message: s.stage === 'test'
            ? `Before I say anything, test your own answer.\n${a.selfTest}`
            : `Every line is correct. Try a harder one:\n${s.challenge}`,
    };
}));

app.post('/api/turn', handle(async ({ id, type, value }) => {
    const s = sessions.get(id);
    if (!s) return { error: 'Session expired. Please upload the photo again.' };

    if (s.stage === 'find') {
        if (type === 'pick' && value === s.wrongStep) {
            s.stage = 'fix';
            return { stage: 'fix', wrongStep: s.wrongStep, message: 'Yes, that is where it broke. Why is that line wrong? Rewrite it correctly.' };
        }
        if (type === 'pick') s.misses += 1;
        if (type === 'confused' || s.misses >= 2) {
            s.stage = 'fix';
            s.level = 1;
            return { stage: 'fix', wrongStep: s.wrongStep, level: s.level, message: 'I have marked the line where it broke. Look at it again. What do you think should change?' };
        }
        return { stage: 'find', message: 'That line is fine. Check each line against the one before it, then tap another.' };
    }

    if (type === 'pick') return { stage: s.stage, message: 'Type your answer in the box below.' };
    if (type === 'confused') s.level = Math.min(s.level + 1, STRATEGIES.length - 1);

    const goal = {
        test: 'The student is testing their own final answer. "correct" is true if they have now realised it does not work.',
        fix: 'The student is correcting the wrong line. "correct" is true only if they reached the right final answer to the original question.',
        challenge: `The student is solving this new question: ${s.challenge}. "correct" is true only if their answer is right.`,
    }[s.stage];

    const r = await askJSON(
        [{ text: JSON.stringify({ question: s.question, steps: s.steps, wrongStep: s.wrongStep, misconception: s.misconception, conversation: s.log, studentSays: type === 'confused' ? 'I am still confused.' : value }) }],
        `You are a warm, brief Class 10 maths tutor. ${goal}
If not correct: ${STRATEGIES[s.level]} Never give the final answer to their question. Do not repeat an earlier explanation.
If they asked a doubt, answer it directly. Keep the reply under 90 words.
Return {"correct": boolean, "reply": string}
Textbook context (use its methods and terms):\n${s.context}`,
    );
    s.log.push({ student: type === 'confused' ? 'confused' : value, tutor: r.reply });

    if (!r.correct) {
        if (type === 'answer' && s.stage !== 'test') s.level = Math.min(s.level + 1, STRATEGIES.length - 1);
        return { stage: s.stage, level: s.level, message: r.reply };
    }
    if (s.stage === 'test') {
        s.stage = 'find';
        return { stage: 'find', message: `${r.reply}\n\nSo something broke along the way. Tap the line where you think it happened.` };
    }
    if (s.stage === 'fix') {
        const kind = s.level === 0 ? 'slightly harder' : 'similar, slightly easier';
        s.challenge = (await askJSON([{ text: s.question }], `Make one ${kind} question that tests this idea: ${s.misconception}. Return {"q": string}`)).q;
        s.stage = 'challenge';
        return { stage: 'challenge', level: s.level, message: `${r.reply}\n\nNow prove it on a new one:\n${s.challenge}` };
    }
    s.stage = 'done';
    return {
        stage: 'done', level: s.level,
        message: r.reply + (s.wrongStep >= 0 ? `\n\nWhere your thinking broke: ${s.misconception}` : ''),
    };
}));

app.listen(3000, () => console.log('Tutor running at http://localhost:3000'));
