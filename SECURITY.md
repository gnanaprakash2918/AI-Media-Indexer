# Reporting a security concern

Use [Report a vulnerability](https://github.com/gnanaprakash2918/AI-Media-Indexer/security/advisories/new) to reach the maintainers privately. Keep sensitive details out of public issues, pull requests and CI logs.

Include the affected commit, deployment profile, operating system, expected behavior and what you observed. Describe the impact and any proposed disclosure date. Use a minimal example with synthetic data. Omit credentials, personal media and identifying logs.

## Deployment boundary

Use the current `main` branch. Historical snapshots and archive tags are for reference. Run the local workspace only on a trusted machine. Keep the development API and browser server on loopback, without port forwarding or a public reverse proxy. The local session represents the machine's owner. Processes on that machine can create sessions.

Use the deployment profile and an approved OIDC configuration for shared environments. Review [the release boundary](docs/architecture.md#release-boundary) before deploying. Local verification alone does not qualify a deployment.
