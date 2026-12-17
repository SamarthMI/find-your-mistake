import 'dotenv/config';
import { Pinecone } from '@pinecone-database/pinecone';
import { PDFLoader } from '@langchain/community/document_loaders/fs/pdf';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';
import { PineconeStore } from '@langchain/pinecone';

const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const FILES = ['jemh1a1.pdf','jemh1a2.pdf', 'jemh1an.pdf', 'jemh1ps.pdf', 'jemh101.pdf', 'jemh102.pdf','jemh103.pdf', 'jemh104.pdf', 'jemh105.pdf', 'jemh106.pdf', 'jemh107.pdf', 'jemh108.pdf', 'jemh109.pdf', 'jemh110.pdf','jemh111.pdf', 'jemh112.pdf', 'jemh113.pdf', 'jemh114.pdf' ];

async function indexDocument() {
    const splitter = new RecursiveCharacterTextSplitter({
        chunkSize: 800,
        chunkOverlap: 150,
    });

    const embeddings = new GoogleGenerativeAIEmbeddings({
        apiKey: process.env.GEMINI_API_KEY,
        model: 'gemini-embedding-001',
        outputDimensionality: 768,
    });

    const pinecone = new Pinecone();
    const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);
    const vectorStore = new PineconeStore(embeddings, { pineconeIndex });

    for (const file of FILES) {
        console.log('Indexing file:', file);
        const rawDocs = await new PDFLoader(`jemh1dd/${file}`).load();
        const chunks = await splitter.splitDocuments(rawDocs);
        const chapter = file.replace('.pdf', '');

        for (const chunk of chunks) {
            chunk.metadata = { ...chunk.metadata, chapter };
        }
        console.log(`${file}: ${chunks.length} chunks`);

        for (let i = 0; i < chunks.length; i += 50) {
            const group = chunks.slice(i, i + 50);
            const ids = group.map((_, j) => `${chapter}-${i + j}`);
            await vectorStore.addDocuments(group, { ids });
            console.log(`Uploaded ${file}: ${i + group.length}/${chunks.length} chunks`);
            await wait(60000);
        }
    }
    console.log('Indexing completed.');
}

indexDocument().catch(console.error);