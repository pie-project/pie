//! An error as OpenAI's API answers one: `{"error": {"message", "type",
//! "param", "code"}}`.

/// An error as OpenAI's API answers one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApiError {
    pub status: u16,
    pub message: String,
    pub param: Option<&'static str>,
}

impl ApiError {
    /// The request's fault, naming the field at fault if one is.
    pub fn invalid(message: impl Into<String>, param: Option<&'static str>) -> ApiError {
        ApiError {
            status: 400,
            message: message.into(),
            param,
        }
    }

    /// The server's fault.
    pub fn server(message: impl Into<String>) -> ApiError {
        ApiError {
            status: 500,
            message: message.into(),
            param: None,
        }
    }

    pub fn kind(&self) -> &'static str {
        if self.status < 500 {
            "invalid_request_error"
        } else {
            "server_error"
        }
    }

    pub fn body(&self) -> Vec<u8> {
        serde_json::json!({
            "error": {
                "message": self.message,
                "type": self.kind(),
                "param": self.param,
                "code": null,
            }
        })
        .to_string()
        .into_bytes()
    }
}

impl From<compat::multipart::MultipartError> for ApiError {
    fn from(e: compat::multipart::MultipartError) -> ApiError {
        ApiError::invalid(e.0, None)
    }
}

impl From<ApiError> for inferlet::Response {
    fn from(e: ApiError) -> inferlet::Response {
        inferlet::Response::bytes(
            e.status,
            &[("content-type".to_string(), "application/json".to_string())],
            &e.body(),
        )
    }
}
