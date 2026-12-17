# Find Your Mistake

A Class 10 maths tutor that helps students find where their own thinking broke.
Upload a photo, test your answer, tap the faulty line, fix it, then prove it on a new question.
If you stay stuck, the tutor changes how it teaches.

## Run it
1. `npm install`
2. Create `.env` with GOOGLE_API_KEY, PINECONE_API_KEY and PINECONE_INDEX_NAME
3. Create a Pinecone dense index (768 dimensions, cosine, no document schema)
4. Put the NCERT chapter PDFs jemh101.pdf and jemh104.pdf in `jemh1dd/`
5. `node index.js`
6. `node server.js`, then open http://localhost:3000