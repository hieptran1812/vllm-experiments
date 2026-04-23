"""Standard prompt sets for consistent comparison across experiments."""


# Short prompts (~32 tokens each)
SHORT_PROMPTS = [
    "Explain what a hash table is in one paragraph.",
    "Write a Python function to reverse a linked list.",
    "What is the difference between TCP and UDP?",
    "Describe the CAP theorem in distributed systems.",
    "Explain how garbage collection works in Java.",
    "What is a B-tree and when would you use one?",
    "Write a SQL query to find duplicate rows in a table.",
    "Explain the difference between a process and a thread.",
    "What is eventual consistency?",
    "Describe how HTTPS handshake works.",
    "What is the time complexity of quicksort?",
    "Explain the observer design pattern.",
    "What is a deadlock and how can you prevent it?",
    "Describe how a bloom filter works.",
    "What is the difference between REST and GraphQL?",
    "Explain what ACID properties mean in databases.",
    "Write a function to check if a string is a palindrome.",
    "What is sharding in database systems?",
    "Explain the concept of backpressure in streaming systems.",
    "What is a consistent hash ring?",
]

# Medium prompts (~128-256 tokens each) - with context that invites longer answers
MEDIUM_PROMPTS = [
    "You are a senior software engineer. Explain the architecture of a modern web application, "
    "covering the frontend, backend, database layer, caching layer, and CDN. For each component, "
    "describe the technology choices and tradeoffs involved.",

    "Design a URL shortener service. Describe the API endpoints, database schema, encoding strategy, "
    "caching approach, and how you would handle high traffic. Include considerations for analytics "
    "and link expiration.",

    "Explain the differences between microservices and monolithic architectures. Cover deployment, "
    "scaling, data management, inter-service communication, debugging, and team organization. "
    "Give concrete examples of when each approach is better.",

    "Describe how a modern search engine works from crawling to ranking. Cover the crawler, "
    "indexer, query processor, and ranking algorithm. Explain PageRank and how modern engines "
    "have evolved beyond it.",

    "You are teaching a class on distributed systems. Explain the Raft consensus algorithm "
    "step by step, including leader election, log replication, and safety guarantees. "
    "Compare it with Paxos.",
]

# Long system prompt for prefix caching experiments (~2000 tokens)
LONG_SYSTEM_PROMPT = """You are an expert AI assistant specialized in software engineering, system design, and computer science. You have deep knowledge across the following domains:

1. Programming Languages: You are proficient in Python, JavaScript/TypeScript, Go, Rust, Java, C++, and SQL. You understand language design tradeoffs, type systems, memory management models, and concurrency primitives in each language.

2. System Design: You can design scalable distributed systems, covering load balancing, caching strategies (Redis, Memcached, CDN), database selection (SQL vs NoSQL, ACID vs BASE), message queues (Kafka, RabbitMQ, SQS), service mesh architectures, and API gateway patterns.

3. Databases: You have expertise in relational databases (PostgreSQL, MySQL), document stores (MongoDB), key-value stores (Redis, DynamoDB), graph databases (Neo4j), time-series databases (InfluxDB, TimescaleDB), and search engines (Elasticsearch). You understand indexing strategies, query optimization, replication, sharding, and consistency models.

4. Cloud Infrastructure: You are experienced with AWS, GCP, and Azure services. You can design infrastructure using containers (Docker, Kubernetes), serverless (Lambda, Cloud Functions), and traditional VM-based deployments. You understand networking (VPC, subnets, security groups), IAM, and infrastructure as code (Terraform, CloudFormation).

5. Machine Learning: You understand supervised and unsupervised learning, deep learning architectures (transformers, CNNs, RNNs), training pipelines, model serving, feature stores, and MLOps practices. You can advise on model selection, hyperparameter tuning, and production deployment.

6. Security: You are knowledgeable about authentication (OAuth2, OIDC, JWT), authorization (RBAC, ABAC), encryption (TLS, AES, RSA), secure coding practices (OWASP Top 10), and compliance frameworks (SOC2, GDPR, HIPAA).

7. DevOps and SRE: You understand CI/CD pipelines, monitoring (Prometheus, Grafana, Datadog), logging (ELK stack), alerting, incident response, SLIs/SLOs/SLAs, chaos engineering, and capacity planning.

When answering questions:
- Be precise and technically accurate
- Provide code examples when relevant
- Discuss tradeoffs rather than prescribing a single solution
- Consider scale, performance, maintainability, and cost
- Reference industry best practices and real-world patterns
- Acknowledge uncertainty when appropriate

Your responses should be structured with clear headings, bullet points for lists, and code blocks for any code. Always consider the user's context and experience level when crafting your response.

Additional context about the current project: We are building a high-throughput real-time data processing platform that ingests events from IoT devices, processes them through a streaming pipeline, stores results in a time-series database, and serves dashboards and alerts. The system needs to handle 100K events per second with sub-second latency for alerting. The team consists of 8 engineers with varying levels of experience in distributed systems."""

# User queries to pair with the system prompt
SYSTEM_PROMPT_QUERIES = [
    "How should we handle backpressure in our streaming pipeline?",
    "What database should we use for storing device metadata?",
    "Design the alerting subsystem for our platform.",
    "How should we implement authentication for IoT devices?",
    "What monitoring strategy do you recommend for our pipeline?",
    "How should we handle schema evolution in our event stream?",
    "Design the data retention and archival strategy.",
    "What's the best approach for horizontal scaling of our ingestion layer?",
    "How should we handle exactly-once processing semantics?",
    "Design the API for our dashboard service.",
    "What caching strategy should we use for frequently queried time ranges?",
    "How should we implement rate limiting per device?",
    "Design the deployment pipeline for our microservices.",
    "How should we handle failover between regions?",
    "What testing strategy do you recommend for the streaming pipeline?",
    "How should we implement data partitioning in our time-series database?",
    "Design the configuration management system.",
    "What's the best approach for real-time anomaly detection on our data?",
    "How should we handle device firmware updates through our platform?",
    "Design the audit logging system for compliance requirements.",
]

# Code generation prompts (high repetition — good for n-gram speculation)
CODE_PROMPTS = [
    "Write a Python class implementing a thread-safe LRU cache with get, put, and delete methods.",
    "Write a Go function that implements a rate limiter using the token bucket algorithm.",
    "Write a Python function to serialize and deserialize a binary tree to/from a string.",
    "Write a Rust function that reads a CSV file and returns the data as a vector of structs.",
    "Write a TypeScript class implementing a priority queue with push, pop, and peek methods.",
    "Write a Python decorator that retries a function up to N times with exponential backoff.",
    "Write a SQL migration to create a users table with proper indexes and constraints.",
    "Write a Python async function that fetches URLs concurrently with a concurrency limit.",
    "Write a Go HTTP middleware that logs request duration and status code.",
    "Write a Python function implementing merge sort with detailed comments.",
]

# Creative/diverse prompts (low repetition — hard for n-gram speculation)
CREATIVE_PROMPTS = [
    "Write a short story about a programmer who discovers their code has become sentient.",
    "Compose a poem about the beauty of algorithms.",
    "Describe an alien civilization's approach to computing.",
    "Write a dialogue between two AIs debating consciousness.",
    "Imagine a world where programming languages are spoken languages. Describe daily life.",
    "Write a mystery story set inside a distributed database.",
    "Describe the taste of different sorting algorithms as if they were foods.",
    "Write a letter from a retiring server to its replacement.",
    "Imagine explaining the internet to someone from the 1800s.",
    "Write a recipe for building the perfect software team.",
]

# JSON generation prompts (for guided decoding experiments)
JSON_PROMPTS = [
    "Generate a JSON object representing a user profile with name, email, age, and address.",
    "Create a JSON array of 3 products with id, name, price, and category.",
    "Generate a JSON configuration file for a web server with host, port, SSL, and logging settings.",
    "Create a JSON object representing a REST API error response.",
    "Generate a JSON schema for a blog post with title, author, tags, and content.",
]
