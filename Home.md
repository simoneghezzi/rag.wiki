Welcome to the rag wiki!

## Retrieval Augmented Generation (RAG) by Zain Hasan - Deeplearning.ai

Retrieval augmented generation means that an LLM gets help by a retriever, that queries a knowledge base, to answer a prompt, and the retriever adds this information to the prompt, together with the user prompt, to augment the LLM generating the response.  
The information is typically a summary of the chunks found, although it could probably be set to just mention the original texts.  
The idea is to give the LLM access to information that the LLM was not trained on, i.e. private documents or a code base.  
The response is more grounded, up to date, and can cite sources, allowing the user to check them.  

<img width="762" height="343" alt="image" src="https://github.com/user-attachments/assets/79fefcd8-018b-4695-91b5-6fdb863b6a54" />

<img width="762" height="130" alt="image" src="https://github.com/user-attachments/assets/d9b36d36-3108-49e8-9926-be2c4dde7c14" />

The retriever is a search engine: when you give it a prompt, the retriever ranks documents that are most relevant to the prompt and add such documents to the prompt. So essentially adds the text of the document (or chunk?) to the prompt, in the format of a json, such as date, title, text, author, etc.  
Like with current search engines, this mechanism needs manual fine tuning at the moment.  
Also note that we are working with clean data already, i.e. documents are nicely stored as json. Real life requires steps to convert i.e. pdf documents to this format.     
Typically, vector databases are used for fast retrieval, but it seems that relational databases could also be used, or will soon converge to offer that kind of service, similar to what Posgres, Snowflake and Databricks do.  

### how retrieval works  








 
