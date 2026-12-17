CREATE TABLE IF NOT EXISTS users (
    id INT UNSIGNED NOT NULL AUTO_INCREMENT,
    name VARCHAR(100) NOT NULL,
    email VARCHAR(255) NOT NULL,
    PRIMARY KEY (id),
    UNIQUE KEY uq_users_email (email)
);

INSERT INTO users (name, email) VALUES
    ('Ahmed', 'ahmed@example.com'),
    ('Sara', 'sara@example.com');
