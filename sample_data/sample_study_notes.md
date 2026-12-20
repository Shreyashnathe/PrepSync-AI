# PrepSync AI Sample Study Notes

These fictional study notes cover **Docker**, **PostgreSQL Indexing**, **Spring Boot Essentials**, **Computer Networks**, and **Redis Basics** for demonstrating RAG-grounded interview preparation.

---

## 1. Docker Fundamentals for Backend Interviews

Docker packages an application along with its runtime, dependencies, and configuration into a lightweight, portable **container**. Containers share the host OS kernel, making them start much faster and consume fewer resources than virtual machines.

### Key Terms
- **Image**: Read-only blueprint built from a Dockerfile containing code, runtime, and dependencies.
- **Container**: A live runnable instance created from a Docker image.
- **Dockerfile**: Script with step-by-step instructions (`FROM`, `COPY`, `RUN`, `EXPOSE`, `CMD`) used to build an image.
- **Volume**: Persistent storage mounted into containers so database data survives restarts.

### Essential Docker Commands
```bash
docker build -t backend-api:1.0 .
docker run -d -p 8080:8080 --name api-container backend-api:1.0
docker ps
docker logs api-container
docker stop api-container && docker rm api-container
```

### Best Practices
- Use slim official base images (e.g., `eclipse-temurin:21-jre-alpine` or `python:3.12-slim`).
- Copy dependency manifests (`pom.xml` / `requirements.txt`) before source code to maximize layer caching.
- Never hardcode secrets or API keys inside a Dockerfile; pass them at runtime via environment variables.

---

## 2. PostgreSQL & SQL Query Optimization

An **index** is a data structure (commonly a **B-Tree** in PostgreSQL) that speeds up read lookups by avoiding full table scans.

### Trade-offs of Indexing
- **Pros**: Dramatically faster `SELECT`, `WHERE`, `JOIN`, and `ORDER BY` queries on indexed columns.
- **Cons**: Extra disk space and slower `INSERT`, `UPDATE`, and `DELETE` operations because indexes must stay updated.

### Checking Query Plans
```sql
EXPLAIN ANALYZE SELECT * FROM events WHERE club_id = 12;
```
Look for `Index Scan` vs `Seq Scan` (sequential scan). Add indexes selectively on foreign keys and frequently filtered high-cardinality columns.

### ACID Properties
- **Atomicity**: A transaction executes completely or rolls back entirely.
- **Consistency**: Transactions preserve database integrity constraints.
- **Isolation**: Concurrent transactions do not corrupt each other's state.
- **Durability**: Committed changes persist even after a crash.

---

## 3. Spring Boot Essentials

Spring Boot simplifies Java backend development using **auto-configuration**, **starter dependencies**, and an **embedded server** (such as Tomcat).

### Common Annotations
- `@RestController`: Combines `@Controller` and `@ResponseBody` to return JSON/XML responses.
- `@Service`: Marks business-logic components managed by the Spring IoC container.
- `@Repository`: Marks data-access components and enables persistence exception translation.
- `@Autowired` / Constructor Injection: Injects dependencies; **constructor injection** is preferred for testability and immutability.

### Layered Architecture
`Controller` (HTTP requests/validation) → `Service` (business logic) → `Repository` (database access via Spring Data JPA).

---

## 4. Redis Caching Basics

**Redis** is an in-memory key-value data store frequently used for caching hot API responses, session storage, and rate limiting.

- **Cache-Aside Pattern**: Check Redis first; on a cache miss, query PostgreSQL, store the result in Redis with a TTL (Time To Live), and return it.
- Setting a sensible TTL prevents stale data and unbounded memory growth.
