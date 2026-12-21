namespace rw {

struct Error
{
	uint32 plugin;
	uint32 code;
};

void setError(Error *e);
Error *getError(Error *e);

#define _ERRORCODE(code, ...) code
char *dbgsprint(uint32 code, ...);
// the text of the last RWERROR, kept for the application to show
void setErrorText(const char *text);
const char *getErrorText(void);

/* ecode is supposed to be in format "(errorcode, printf-arguments..)" */
#define RWERROR(ecode) do{          \
	rw::Error _e;                   \
	_e.plugin = PLUGIN_ID;      \
	_e.code = _ERRORCODE ecode; \
	fprintf(stderr, "%s:%d: ", __FILE__, __LINE__); \
	const char *_s = rw::dbgsprint ecode; \
	fprintf(stderr, "%s\n", _s);    \
	rw::setErrorText(_s);           \
	rw::setError(&_e);              \
}while(0)

}
